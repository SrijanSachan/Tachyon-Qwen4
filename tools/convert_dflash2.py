#!/usr/bin/env python3
"""
Standalone NumPy converter for DFlash2 (Qwen4-35B-A3B speculative draft head).
Reads model.safetensors + config.json using only Python stdlib + NumPy and writes:
  1. dflash2_q8_0.bin   (packed Q8_0 / BF16 / FP32 binary matching include/dflash2_format.hpp)
  2. dflash2_oracle.bin (FP32 golden parity test inputs & outputs for Sprint E2.2 C++/CUDA self-test)
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Format constants matching include/dflash2_format.hpp
MAGIC_MODEL = b"DF2Q8001"
VERSION_MODEL = 1
PAYLOAD_ALIGN = 64

MAGIC_ORACLE = b"DF2ORC01"
VERSION_ORACLE = 1

DTYPE_FP32 = 0
DTYPE_BF16 = 1
DTYPE_Q8_0 = 2
DTYPE_Q4_0 = 3

RES_VRAM = 0
RES_HOST_RAM = 1

HEADER_FMT = "<8s25I2f3I"
ENTRY_FMT = "<80s8I2Q"
ORACLE_HEADER_FMT = "<8s8Ii5I"

assert struct.calcsize(HEADER_FMT) == 128
assert struct.calcsize(ENTRY_FMT) == 128
assert struct.calcsize(ORACLE_HEADER_FMT) == 64


def align_up(x: int, align: int = PAYLOAD_ALIGN) -> int:
    return (x + align - 1) & ~(align - 1)


def bf16_to_fp32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 array to float32 without precision loss."""
    u32 = raw_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def fp32_to_q8_0_bytes(arr_f32: np.ndarray) -> bytes:
    """
    Pack float32 tensor into GGML block_q8_0 format:
      struct block_q8_0 { uint16_t d_fp16; int8_t qs[32]; }; // 34 bytes
    Each row (last dimension) must be a multiple of 32.
    """
    assert arr_f32.shape[-1] % 32 == 0, f"Last dim {arr_f32.shape[-1]} not divisible by 32"
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1)
    d_f32 = amax / 127.0
    d_f16 = d_f32.astype(np.float16)
    # Use exact float16 scale for quantization parity with dequantization
    d_eff = d_f16.astype(np.float32)
    inv_d = np.where(d_eff > 0.0, 1.0 / d_eff, 0.0)[:, None]
    qs = np.clip(np.rint(x * inv_d), -127, 127).astype(np.int8)

    n_blocks = x.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint16).view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def q8_0_bytes_to_fp32(raw_bytes: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML block_q8_0 bytes back to float32."""
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 34)
    d_f16 = blocks[:, :2].copy().view(np.float16).reshape(-1, 1).astype(np.float32)
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)
    return (d_f16 * qs).reshape(shape)


def fp32_to_q4_0_bytes(arr_f32: np.ndarray) -> bytes:
    """
    Pack float32 tensor into GGML block_q4_0 format:
      struct block_q4_0 { uint16_t d_fp16; uint8_t qs[16]; }; // 18 bytes
    Matches ggml quantize_row_q4_0_ref:
      amax_idx = argmax(|x|), max_signed = x[amax_idx]
      d = max_signed / -8.0f (stored as IEEE-754 fp16)
      id = (d != 0) ? 1.0f / d : 0.0f
      xi = clip(int(x * id + 8.5f), 0, 15)
      low nibble = element j (0..15), high nibble = element j + 16
    """
    assert arr_f32.shape[-1] % 32 == 0, f"Last dim {arr_f32.shape[-1]} not divisible by 32"
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 32)
    n_blocks = x.shape[0]
    amax_idx = np.argmax(np.abs(x), axis=1)
    max_signed = x[np.arange(n_blocks), amax_idx]
    d_f32 = max_signed / -8.0
    d_f16 = d_f32.astype(np.float16)
    d_eff = d_f16.astype(np.float32)
    inv_d = np.where(d_eff != 0.0, 1.0 / d_eff, 0.0)[:, None]
    q = np.clip((x * inv_d + 8.5).astype(np.int32), 0, 15).astype(np.uint8)
    packed = q[:, :16] | (q[:, 16:] << 4)

    out = np.empty((n_blocks, 18), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint16).view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = packed
    return out.tobytes()


def q4_0_bytes_to_fp32(raw_bytes: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML block_q4_0 bytes back to float32."""
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 18)
    d_f16 = blocks[:, :2].copy().view(np.float16).reshape(-1, 1).astype(np.float32)
    qs = blocks[:, 2:]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = ((qs >> 4) & 0x0F).astype(np.float32) - 8.0
    out = np.concatenate([lo, hi], axis=1) * d_f16
    return out.reshape(shape)


def classify_tensor(name: str, quant_mode: str = "q8_0") -> Tuple[int, int]:
    """Return (dtype, residency) for each DFlash2 tensor name."""
    # Host-RAM BF16 codebooks (0 MiB VRAM)
    if name in (
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ):
        return (DTYPE_BF16, RES_HOST_RAM)

    # VRAM BF16 conv kernel projections (NEVER quantize)
    if name.endswith(".attention_conv.kernel_projection.weight") or name.endswith(
        ".mlp_conv.kernel_projection.weight"
    ):
        return (DTYPE_BF16, RES_VRAM)

    # VRAM fc.weight stays Q8_0 in both q8_0 and q4_0 mixed-precision modes
    if name == "fc.weight":
        return (DTYPE_Q8_0, RES_VRAM)

    # VRAM 35 transformer layer linears
    for suffix in (
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.down_proj.weight",
    ):
        if name.endswith(suffix):
            return (DTYPE_Q4_0 if quant_mode == "q4_0" else DTYPE_Q8_0, RES_VRAM)

    # VRAM FP32 norms, base_kernel, and selector hidden_projection
    if (
        name in (
            "hidden_norm.weight",
            "norm.weight",
            "candidate_selector.hidden_projection.weight",
        )
        or name.endswith("layernorm.weight")
        or name.endswith(".q_norm.weight")
        or name.endswith(".k_norm.weight")
        or name.endswith(".base_kernel")
    ):
        return (DTYPE_FP32, RES_VRAM)

    raise ValueError(f"Unclassified tensor: {name}")


def load_safetensors(path: Path) -> Dict[str, Tuple[str, Tuple[int, ...], bytes]]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
        for name in sorted(k for k in header if k != "__metadata__"):
            meta = header[name]
            off0, off1 = meta["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            tensors[name] = (meta["dtype"], tuple(meta["shape"]), raw)
    return tensors


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def apply_rope_neox(x: np.ndarray, positions: np.ndarray, rope_theta: float) -> np.ndarray:
    """
    NeoX RoPE matching src/gpu_kernels.cu:
      half_r = head_dim // 2
      pair   = [0 .. half_r-1]
      freq   = 1 / rope_theta^(2 * pair / head_dim)
      out[pair]          = x[pair] * cos - x[pair + half_r] * sin
      out[pair + half_r] = x[pair] * sin + x[pair + half_r] * cos
    x shape: [T, n_heads, head_dim]
    """
    hd = x.shape[-1]
    half = hd // 2
    pair = np.arange(half, dtype=np.float32)
    freqs = 1.0 / (rope_theta ** (2.0 * pair / float(hd)))
    angles = positions[:, None].astype(np.float32) * freqs[None, :]  # [T, half]
    c = np.cos(angles)[:, None, :]
    s = np.sin(angles)[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1).astype(np.float32)


def run_causal_conv_2tap(
    x: np.ndarray,
    base_k: np.ndarray,
    dyn_coeffs: np.ndarray,
    group_size: int,
) -> np.ndarray:
    """
    x: [B, H]
    base_k: [2, H]  (tap, channel)
    dyn_coeffs: [B, 2, H // group_size] (pos, tap, group)
    out[i, c] = w0[i, c] * x[i, c] + (i > 0 ? w1[i, c] * x[i-1, c] : 0)
    """
    b, h = x.shape
    w = base_k[None, :, :] + np.repeat(dyn_coeffs, group_size, axis=-1)  # [B, 2, H]
    out = w[:, 0, :] * x
    if b > 1:
        out[1:] += w[1:, 1, :] * x[:-1]
    return out.astype(np.float32)


def run_dflash2_forward(
    w: Dict[str, np.ndarray],
    cfg: dict,
    ctx_taps: np.ndarray,
    block_emb: np.ndarray,
    cand_ids: np.ndarray,
    unary_logits: np.ndarray,
    pos_anchor: int,
    anchor_tok: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dc = cfg["dflash_config"]
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    num_layers = int(cfg["num_hidden_layers"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    is_causal = bool(cfg.get("is_causal", True))
    group_size = int(dc["conv_group_size"])
    n_groups = int(cfg["hidden_size"]) // group_size
    b_size = block_emb.shape[0]
    t_ctx = ctx_taps.shape[0]
    kv_repeat = n_q // n_kv

    # 1. Context feature projection + norm
    ctx_feat = rms_norm(ctx_taps @ w["fc.weight"].T, w["hidden_norm.weight"], eps)
    pos_ctx = np.arange(pos_anchor - t_ctx, pos_anchor, dtype=np.int32)
    pos_blk = np.arange(pos_anchor, pos_anchor + b_size, dtype=np.int32)

    residual = block_emb.astype(np.float32).copy()

    # 2. Five draft layers
    for l in range(num_layers):
        p = f"layers.{l}."

        # Pre-project context KV for this layer
        k_ctx = (ctx_feat @ w[p + "self_attn.k_proj.weight"].T).reshape(t_ctx, n_kv, hd)
        v_ctx = (ctx_feat @ w[p + "self_attn.v_proj.weight"].T).reshape(t_ctx, n_kv, hd)
        k_ctx = rms_norm(k_ctx, w[p + "self_attn.k_norm.weight"], eps)
        k_ctx = apply_rope_neox(k_ctx, pos_ctx, rope_theta)

        # Attention block
        x = rms_norm(residual, w[p + "input_layernorm.weight"], eps)
        ac_base = w[p + "attention_conv.base_kernel"]  # [2, 2, H]
        ac_coeff = (x @ w[p + "attention_conv.kernel_projection.weight"].T).reshape(
            b_size, 2, 2, n_groups
        )
        x_prep = run_causal_conv_2tap(x, ac_base[0], ac_coeff[:, 0], group_size)

        q = (x_prep @ w[p + "self_attn.q_proj.weight"].T).reshape(b_size, n_q, hd)
        k_b = (x_prep @ w[p + "self_attn.k_proj.weight"].T).reshape(b_size, n_kv, hd)
        v_b = (x_prep @ w[p + "self_attn.v_proj.weight"].T).reshape(b_size, n_kv, hd)

        q = rms_norm(q, w[p + "self_attn.q_norm.weight"], eps)
        k_b = rms_norm(k_b, w[p + "self_attn.k_norm.weight"], eps)
        q = apply_rope_neox(q, pos_blk, rope_theta)
        k_b = apply_rope_neox(k_b, pos_blk, rope_theta)

        k_all = np.concatenate([k_ctx, k_b], axis=0)  # [T_ctx + B, n_kv, hd]
        v_all = np.concatenate([v_ctx, v_b], axis=0)

        scale = 1.0 / math.sqrt(float(hd))
        attn_out = np.empty((b_size, n_q, hd), dtype=np.float32)
        for qh in range(n_q):
            kvh = qh // kv_repeat
            scores = (q[:, qh, :] @ k_all[:, kvh, :].T) * scale  # [B, T_ctx + B]
            if is_causal:
                for i in range(b_size):
                    max_col = t_ctx + i
                    if max_col + 1 < scores.shape[1]:
                        scores[i, max_col + 1 :] = -1.0e30
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            attn_out[:, qh, :] = probs @ v_all[:, kvh, :]

        attn_proj = attn_out.reshape(b_size, -1) @ w[p + "self_attn.o_proj.weight"].T
        attn_fin = run_causal_conv_2tap(attn_proj, ac_base[1], ac_coeff[:, 1], group_size)
        residual = residual + attn_fin

        # MLP block
        xm = rms_norm(residual, w[p + "post_attention_layernorm.weight"], eps)
        mc_base = w[p + "mlp_conv.base_kernel"]  # [2, 2, H]
        mc_coeff = (xm @ w[p + "mlp_conv.kernel_projection.weight"].T).reshape(
            b_size, 2, 2, n_groups
        )
        xm_prep = run_causal_conv_2tap(xm, mc_base[0], mc_coeff[:, 0], group_size)

        gate = xm_prep @ w[p + "mlp.gate_proj.weight"].T
        up = xm_prep @ w[p + "mlp.up_proj.weight"].T
        mlp_h = (silu(gate) * up) @ w[p + "mlp.down_proj.weight"].T
        mlp_fin = run_causal_conv_2tap(mlp_h, mc_base[1], mc_coeff[:, 1], group_size)
        residual = residual + mlp_fin

    # 3. Final norm + selector hidden projection
    h_final = rms_norm(residual, w["norm.weight"], eps)
    h_sel = h_final[1:] @ w["candidate_selector.hidden_projection.weight"].T  # [B-1, rank]

    # 4. Markov candidate selector walk
    pred_cb = w["candidate_selector.predecessor_codebook"]
    succ_cb = w["candidate_selector.successor_codebook"]
    n_slots, top_k = cand_ids.shape
    sel_scores = np.empty((n_slots, top_k), dtype=np.float32)
    sel_tokens = np.empty((n_slots,), dtype=np.int32)
    pred = int(anchor_tok)
    for slot in range(n_slots):
        ctx_vec = pred_cb[pred] * h_sel[slot]
        c_ids = cand_ids[slot]
        pair_scores = succ_cb[c_ids] @ ctx_vec
        sc = unary_logits[slot] + pair_scores
        sel_scores[slot] = sc
        best_m = int(np.argmax(sc))
        sel_tokens[slot] = int(c_ids[best_m])
        pred = int(c_ids[best_m])

    return ctx_feat, h_final, h_sel, sel_scores, sel_tokens


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Convert DFlash2 safetensors to packed binary format.")
    parser.add_argument("dflash2_dir", type=Path, help="Directory containing config.json and model.safetensors")
    parser.add_argument("--quant", choices=["q8_0", "q4_0"], default="q8_0", help="Layer linear quantization format")
    args = parser.parse_args()

    model_dir: Path = args.dflash2_dir
    quant_mode: str = args.quant
    cfg_path = model_dir / "config.json"
    st_path = model_dir / "model.safetensors"
    out_model_path = model_dir / (f"dflash2_{quant_mode}.bin")
    out_oracle_path = model_dir / "dflash2_oracle.bin"

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    dc = cfg["dflash_config"]

    print("=== DFlash2 config.json ===")
    target_ids = [int(x) for x in dc["target_layer_ids"]]
    print(f"  hidden_size       : {cfg['hidden_size']}")
    print(f"  intermediate_size : {cfg['intermediate_size']}")
    print(f"  num_hidden_layers : {cfg['num_hidden_layers']}")
    print(f"  q_heads / kv_heads: {cfg['num_attention_heads']} / {cfg['num_key_value_heads']} (head_dim={cfg['head_dim']})")
    print(f"  rms_norm_eps      : {cfg['rms_norm_eps']}")
    print(f"  rope_theta        : {cfg['rope_theta']} (neox={cfg.get('rope_is_neox_style', True)})")
    print(f"  sliding_window    : {cfg['sliding_window']} (is_causal={cfg.get('is_causal', True)})")
    print(f"  vocab_size        : {cfg['vocab_size']}")
    print(f"  block_size        : {dc['block_size']} | mask_token_id={dc['mask_token_id']}")
    print(f"  target_layer_ids  : {target_ids}")
    print(f"  conv kernel/group : {dc['conv_kernel_size']} / {dc['conv_group_size']}")
    print(f"  selector rank/topK: {dc['selector_rank']} / {dc['selector_top_k']}")

    print(f"\nLoading {st_path} ...")
    raw_tensors = load_safetensors(st_path)
    num_tensors = len(raw_tensors)
    assert num_tensors == 81, f"Expected 81 tensors, got {num_tensors}"

    # Convert payloads and keep FP32 exact + Q8_0 dequantized dicts for oracle generation
    packed_entries: List[Tuple[str, int, int, Tuple[int, ...], bytes]] = []
    weights_exact: Dict[str, np.ndarray] = {}
    weights_q8: Dict[str, np.ndarray] = {}

    vram_bytes = {DTYPE_FP32: 0, DTYPE_BF16: 0, DTYPE_Q8_0: 0, DTYPE_Q4_0: 0}
    host_bytes = {DTYPE_FP32: 0, DTYPE_BF16: 0, DTYPE_Q8_0: 0, DTYPE_Q4_0: 0}
    counts = {
        (DTYPE_Q4_0, RES_VRAM): 0,
        (DTYPE_Q8_0, RES_VRAM): 0,
        (DTYPE_BF16, RES_VRAM): 0,
        (DTYPE_FP32, RES_VRAM): 0,
        (DTYPE_BF16, RES_HOST_RAM): 0,
    }

    for name, (src_dtype, shape, raw) in raw_tensors.items():
        if src_dtype != "BF16":
            raise ValueError(f"Expected BF16 source tensor for {name}, got {src_dtype}")
        dst_dtype, residency = classify_tensor(name, quant_mode)
        raw_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        f32 = bf16_to_fp32(raw_u16)
        weights_exact[name] = f32

        if dst_dtype == DTYPE_Q4_0:
            payload = fp32_to_q4_0_bytes(f32)
            weights_q8[name] = q4_0_bytes_to_fp32(payload, shape)
        elif dst_dtype == DTYPE_Q8_0:
            payload = fp32_to_q8_0_bytes(f32)
            weights_q8[name] = q8_0_bytes_to_fp32(payload, shape)
        elif dst_dtype == DTYPE_BF16:
            payload = raw
            weights_q8[name] = f32
        elif dst_dtype == DTYPE_FP32:
            payload = np.ascontiguousarray(f32, dtype="<f4").tobytes()
            weights_q8[name] = f32
        else:
            raise AssertionError(f"Unhandled dtype {dst_dtype}")

        packed_entries.append((name, dst_dtype, residency, shape, payload))
        counts[(dst_dtype, residency)] += 1
        if residency == RES_VRAM:
            vram_bytes[dst_dtype] += len(payload)
        else:
            host_bytes[dst_dtype] += len(payload)

    # Write packed binary dflash2_q8_0.bin
    target_padded = target_ids + [0] * (8 - len(target_ids))
    header_bytes = struct.pack(
        HEADER_FMT,
        MAGIC_MODEL,
        VERSION_MODEL,
        int(cfg["hidden_size"]),
        int(cfg["intermediate_size"]),
        int(cfg["num_hidden_layers"]),
        int(cfg["num_attention_heads"]),
        int(cfg["num_key_value_heads"]),
        int(cfg["head_dim"]),
        int(cfg["sliding_window"]),
        int(cfg["vocab_size"]),
        int(dc["block_size"]),
        int(dc["mask_token_id"]),
        int(dc["conv_kernel_size"]),
        int(dc["conv_group_size"]),
        int(dc["selector_rank"]),
        int(dc["selector_top_k"]),
        1 if cfg.get("is_causal", True) else 0,
        len(target_ids),
        *target_padded,
        float(cfg["rms_norm_eps"]),
        float(cfg["rope_theta"]),
        num_tensors,
        0,
        0,
    )

    dir_bytes = num_tensors * struct.calcsize(ENTRY_FMT)
    cur_off = align_up(len(header_bytes) + dir_bytes, PAYLOAD_ALIGN)
    offsets: List[int] = []
    for _, _, _, _, payload in packed_entries:
        offsets.append(cur_off)
        cur_off = align_up(cur_off + len(payload), PAYLOAD_ALIGN)

    with open(out_model_path, "wb") as f:
        f.write(header_bytes)
        for (name, dst_dtype, residency, shape, payload), off in zip(packed_entries, offsets):
            name_b = name.encode("utf-8")
            assert len(name_b) < 80, f"Tensor name too long: {name}"
            shape_padded = list(shape) + [0] * (4 - len(shape))
            f.write(
                struct.pack(
                    ENTRY_FMT,
                    name_b,
                    dst_dtype,
                    residency,
                    len(shape),
                    *shape_padded,
                    0,
                    off,
                    len(payload),
                )
            )
        for (_, _, _, _, payload), off in zip(packed_entries, offsets):
            pad = off - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(payload)
        end_pad = cur_off - f.tell()
        if end_pad > 0:
            f.write(b"\x00" * end_pad)

    MiB = 1024.0 * 1024.0
    vram_total = sum(vram_bytes.values())
    host_total = sum(host_bytes.values())
    file_size = os.path.getsize(out_model_path)

    print(f"\n=== Packed {out_model_path.name} ({num_tensors} tensors, quant={quant_mode}) ===")
    print(f"  File size     : {file_size / MiB:.2f} MiB ({file_size:,} bytes)")
    if counts[(DTYPE_Q4_0, RES_VRAM)] > 0:
        print(f"  VRAM Q4_0     : {counts[(DTYPE_Q4_0, RES_VRAM)]:2d} tensors | {vram_bytes[DTYPE_Q4_0] / MiB:7.2f} MiB")
    print(f"  VRAM Q8_0     : {counts[(DTYPE_Q8_0, RES_VRAM)]:2d} tensors | {vram_bytes[DTYPE_Q8_0] / MiB:7.2f} MiB")
    print(f"  VRAM BF16     : {counts[(DTYPE_BF16, RES_VRAM)]:2d} tensors | {vram_bytes[DTYPE_BF16] / MiB:7.2f} MiB")
    print(f"  VRAM FP32     : {counts[(DTYPE_FP32, RES_VRAM)]:2d} tensors | {vram_bytes[DTYPE_FP32] / MiB:7.2f} MiB")
    print(f"  VRAM TOTAL    : {vram_total / MiB:7.2f} MiB")
    print(f"  Host RAM BF16 : {counts[(DTYPE_BF16, RES_HOST_RAM)]:2d} tensors | {host_bytes[DTYPE_BF16] / MiB:7.2f} MiB")
    print(f"  Host TOTAL    : {host_total / MiB:7.2f} MiB")

    # Build FP32 golden parity oracle
    print(f"\nGenerating golden parity oracle {out_oracle_path.name} ...")
    rng = np.random.default_rng(42)
    t_ctx = 4
    b_size = int(dc["block_size"])
    hidden = int(cfg["hidden_size"])
    n_taps = len(target_ids)
    sel_top_k = int(dc["selector_top_k"])
    sel_rank = int(dc["selector_rank"])
    vocab_size = int(cfg["vocab_size"])
    pos_anchor = 4
    anchor_tok = 100

    ctx_taps = (rng.standard_normal((t_ctx, n_taps * hidden)) * 0.25).astype(np.float32)
    block_emb = (rng.standard_normal((b_size, hidden)) * 0.25).astype(np.float32)
    cand_ids = rng.integers(0, vocab_size, size=(b_size - 1, sel_top_k), dtype=np.int32)
    unary_logits = (rng.standard_normal((b_size - 1, sel_top_k)) * 1.0).astype(np.float32)

    ex_ctx, ex_hf, ex_hs, ex_sc, ex_tok = run_dflash2_forward(
        weights_exact, cfg, ctx_taps, block_emb, cand_ids, unary_logits, pos_anchor, anchor_tok
    )
    q8_ctx, q8_hf, q8_hs, q8_sc, q8_tok = run_dflash2_forward(
        weights_q8, cfg, ctx_taps, block_emb, cand_ids, unary_logits, pos_anchor, anchor_tok
    )

    if quant_mode == "q8_0":
        orc_header = struct.pack(
            ORACLE_HEADER_FMT,
            MAGIC_ORACLE,
            VERSION_ORACLE,
            t_ctx,
            b_size,
            hidden,
            n_taps,
            sel_rank,
            sel_top_k,
            pos_anchor,
            anchor_tok,
            1,
            0,
            0,
            0,
            0,
        )
        with open(out_oracle_path, "wb") as f:
            f.write(orc_header)
            for arr in (
                ctx_taps.astype("<f4"),
                block_emb.astype("<f4"),
                cand_ids.astype("<i4"),
                unary_logits.astype("<f4"),
                ex_ctx.astype("<f4"),
                ex_hf.astype("<f4"),
                ex_hs.astype("<f4"),
                ex_sc.astype("<f4"),
                ex_tok.astype("<i4"),
                q8_ctx.astype("<f4"),
                q8_hf.astype("<f4"),
                q8_hs.astype("<f4"),
                q8_sc.astype("<f4"),
                q8_tok.astype("<i4"),
            ):
                f.write(np.ascontiguousarray(arr).tobytes())
        print(f"  Oracle size   : {os.path.getsize(out_oracle_path):,} bytes")
    else:
        print(f"  (Keeping existing {out_oracle_path.name} untouched in --quant {quant_mode} mode)")

    def stats(name: str, exact: np.ndarray, q8: np.ndarray) -> None:
        diff = np.abs(exact - q8)
        rms_e = float(np.sqrt(np.mean(exact * exact)))
        rel = float(np.sqrt(np.mean(diff * diff)) / max(rms_e, 1e-8))
        print(
            f"  {name:11s}: rms={rms_e:.4f} | max_abs_diff={float(np.max(diff)):.5f} | "
            f"rel_rmse={rel * 100.0:.3f}%"
        )

    tag = "Q4" if quant_mode == "q4_0" else "Q8"
    stats("ctx_feat", ex_ctx, q8_ctx)
    stats("h_final", ex_hf, q8_hf)
    stats("h_sel", ex_hs, q8_hs)
    stats("sel_scores", ex_sc, q8_sc)
    print(f"  sel_tokens EX : {ex_tok.tolist()}")
    print(f"  sel_tokens {tag} : {q8_tok.tolist()} ({int(np.sum(ex_tok == q8_tok))}/{len(ex_tok)} match)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
