#pragma once

#include <cstdint>
#include <cstring>

namespace qwen4 {

enum class DFlash2Dtype : uint32_t {
    FP32 = 0,
    BF16 = 1,
    Q8_0 = 2,
    Q4_0 = 3, // GGML block_q4_0: 18 bytes per 32 weights (uint16_t d_fp16 + 16 packed nibble bytes)
};

enum class DFlash2Residency : uint32_t {
    VRAM     = 0,
    HOST_RAM = 1,
};

inline constexpr char     kDFlash2Magic[8]       = {'D', 'F', '2', 'Q', '8', '0', '0', '1'};
inline constexpr uint32_t kDFlash2FormatVersion  = 1u;
inline constexpr uint64_t kDFlash2PayloadAlign   = 64u;

inline constexpr char     kDFlash2OracleMagic[8] = {'D', 'F', '2', 'O', 'R', 'C', '0', '1'};
inline constexpr uint32_t kDFlash2OracleVersion  = 1u;

struct DFlash2Header {
    char     magic[8];
    uint32_t version;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t sliding_window;
    uint32_t vocab_size;
    uint32_t block_size;
    uint32_t mask_token_id;
    uint32_t conv_kernel_size;
    uint32_t conv_group_size;
    uint32_t selector_rank;
    uint32_t selector_top_k;
    uint32_t is_causal;
    uint32_t num_target_layers;
    uint32_t target_layer_ids[8];
    float    rms_norm_eps;
    float    rope_theta;
    uint32_t num_tensors;
    uint32_t reserved;
    uint32_t reserved2;
};
static_assert(sizeof(DFlash2Header) == 128, "DFlash2Header must be 128 bytes");

struct DFlash2TensorEntry {
    char     name[80];
    uint32_t dtype;       // DFlash2Dtype
    uint32_t residency;   // DFlash2Residency
    uint32_t ndims;
    uint32_t shape[4];
    uint32_t reserved;
    uint64_t data_offset; // byte offset from start of file (64-byte aligned)
    uint64_t nbytes;
};
static_assert(sizeof(DFlash2TensorEntry) == 128, "DFlash2TensorEntry must be 128 bytes");

struct DFlash2OracleHeader {
    char     magic[8];
    uint32_t version;
    uint32_t t_ctx;
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t num_target_layers;
    uint32_t selector_rank;
    uint32_t selector_top_k;
    uint32_t pos_anchor;
    int32_t  anchor_tok;
    uint32_t has_q8_outputs; // 1 if Q8_0 dequantized-weight outputs follow exact outputs
    uint32_t reserved[4];
};
static_assert(sizeof(DFlash2OracleHeader) == 64, "DFlash2OracleHeader must be 64 bytes");

inline bool dflash2_check_magic(const DFlash2Header& h) noexcept {
    return std::memcmp(h.magic, kDFlash2Magic, 8) == 0 && h.version == kDFlash2FormatVersion;
}

inline bool dflash2_check_oracle_magic(const DFlash2OracleHeader& h) noexcept {
    return std::memcmp(h.magic, kDFlash2OracleMagic, 8) == 0 && h.version == kDFlash2OracleVersion;
}

} // namespace qwen4
