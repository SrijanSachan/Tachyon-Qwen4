#pragma once

namespace qwen4 {

inline constexpr const char kWebUiHtml[] = R"QWEN4_UI(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Qwen4-35B-A3B · Local Engine</title>
<style>
  :root {
    --bg: #0b0d12;
    --panel: #11151d;
    --panel-2: #171c26;
    --border: #242b38;
    --text: #e6eaf2;
    --muted: #8b95a8;
    --accent: #3b82f6;
    --accent-2: #2563eb;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
    --code-bg: #0d1016;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif; font-size: 14px; }
  body { display: flex; flex-direction: column; overflow: hidden; }

  /* Top HUD */
  .hud {
    height: 52px; flex: 0 0 52px; display: flex; align-items: center; gap: 10px;
    padding: 0 14px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .btn-icon {
    background: var(--panel-2); border: 1px solid var(--border); color: var(--text);
    border-radius: 8px; padding: 6px 10px; cursor: pointer; font-size: 13px;
  }
  .btn-icon:hover { border-color: #3a4559; }
  .brand { font-weight: 700; letter-spacing: -0.01em; display: flex; align-items: center; gap: 8px; white-space: nowrap; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px rgba(16,185,129,0.7); }
  .badges { display: flex; align-items: center; gap: 8px; flex: 1; overflow-x: auto; padding-bottom: 1px; }
  .badge {
    font-size: 12px; color: var(--muted); background: var(--panel-2); border: 1px solid var(--border);
    padding: 4px 9px; border-radius: 999px; white-space: nowrap; display: inline-flex; align-items: center; gap: 6px;
  }
  .badge b { color: var(--text); font-weight: 600; }
  .kv-pill.fp16 { color: #6ee7b7; border-color: rgba(16,185,129,0.45); background: rgba(16,185,129,0.1); }
  .kv-pill.k8v4 { color: #fcd34d; border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.1); }
  .ctx-bar { width: 64px; height: 6px; border-radius: 99px; background: #222938; overflow: hidden; display: inline-block; }
  .ctx-fill { height: 100%; background: var(--accent); width: 0%; transition: width .2s ease; }

  /* Layout */
  .main { flex: 1; display: flex; min-height: 0; overflow: hidden; }
  .sidebar {
    width: 300px; flex: 0 0 300px; background: var(--panel); border-right: 1px solid var(--border);
    padding: 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 16px;
    transition: margin-left .2s ease;
  }
  .sidebar.collapsed { margin-left: -300px; }
  .sec-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 8px; font-weight: 600; }
  .seg { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; background: var(--bg); padding: 4px; border-radius: 10px; border: 1px solid var(--border); }
  .seg-3 { grid-template-columns: 1fr 1fr 1fr; }
  .seg button {
    border: 0; border-radius: 7px; padding: 7px 6px; background: transparent; color: var(--muted);
    cursor: pointer; font-size: 12px; font-weight: 600; transition: all .15s;
  }
  .seg button.active { background: var(--panel-2); color: var(--text); box-shadow: inset 0 0 0 1px #364155; }
  .seg button.active.fp16 { color: #6ee7b7; box-shadow: inset 0 0 0 1px rgba(16,185,129,0.5); background: rgba(16,185,129,0.1); }
  .seg button.active.k8v4 { color: #fcd34d; box-shadow: inset 0 0 0 1px rgba(245,158,11,0.5); background: rgba(245,158,11,0.1); }
  .hint { font-size: 11px; color: var(--muted); margin-top: 6px; line-height: 1.4; }

  .toggle-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 9px 10px; background: var(--panel-2); border: 1px solid var(--border); border-radius: 9px; margin-bottom: 8px;
  }
  .toggle-row label { font-size: 12.5px; font-weight: 500; cursor: pointer; }
  .toggle-row small { display: block; font-size: 11px; color: var(--muted); }
  input[type="checkbox"] { width: 16px; height: 16px; accent-color: var(--accent); cursor: pointer; }

  .slider-row { margin-bottom: 12px; }
  .slider-head { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 6px; color: var(--muted); }
  .slider-head b { color: var(--text); }
  input[type="range"] { width: 100%; accent-color: var(--accent); }

  textarea.sys {
    width: 100%; min-height: 68px; background: var(--bg); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12px; resize: vertical;
  }
  .btn-primary {
    width: 100%; padding: 9px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text); font-weight: 600; cursor: pointer; font-size: 12.5px;
  }
  .btn-primary:hover { border-color: var(--accent); color: #fff; }

  /* Chat Area */
  .chat-wrap { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  .messages { flex: 1; overflow-y: auto; padding: 24px 20px; display: flex; flex-direction: column; gap: 18px; }
  .msg { max-width: 860px; width: 100%; margin: 0 auto; display: flex; flex-direction: column; gap: 6px; }
  .msg.user { align-items: flex-end; }
  .bubble {
    padding: 12px 16px; border-radius: 14px; line-height: 1.6; max-width: 100%; word-wrap: break-word;
  }
  .msg.user .bubble { background: #1e2a44; border: 1px solid #2d3f66; border-bottom-right-radius: 4px; max-width: 78%; white-space: pre-wrap; }
  .msg.assistant .bubble { background: var(--panel); border: 1px solid var(--border); border-bottom-left-radius: 4px; width: 100%; }

  /* Think Drawer */
  details.think {
    background: #10141c; border: 1px solid #232a38; border-radius: 10px; margin-bottom: 10px; overflow: hidden;
  }
  details.think summary {
    padding: 7px 12px; cursor: pointer; font-size: 12px; color: var(--muted); user-select: none;
    list-style: none; display: flex; align-items: center; gap: 8px; background: #141923;
  }
  details.think summary::before { content: "▸"; transition: transform .15s; }
  details.think[open] summary::before { transform: rotate(90deg); }
  .think-body { padding: 10px 12px; font-size: 12.5px; color: #9aa5b8; white-space: pre-wrap; line-height: 1.5; border-top: 1px solid #1e2532; max-height: 280px; overflow-y: auto; }
  .pulse { display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: var(--amber); animation: pulse 1.1s infinite; }
  @keyframes pulse { 0%,100% { opacity: .25; } 50% { opacity: 1; } }

  /* Markdown */
  .md p { margin-bottom: 8px; }
  .md p:last-child { margin-bottom: 0; }
  .md h1, .md h2, .md h3 { margin: 12px 0 6px; font-weight: 700; }
  .md ul { margin: 6px 0 8px 20px; }
  .md code.inline { background: var(--code-bg); border: 1px solid var(--border); padding: 1px 5px; border-radius: 5px; font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace; font-size: 12.5px; }
  .code-block { margin: 10px 0; background: var(--code-bg); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  .code-head { display: flex; justify-content: space-between; align-items: center; padding: 5px 10px; background: #141923; border-bottom: 1px solid var(--border); font-size: 11px; color: var(--muted); }
  .copy-btn { background: transparent; border: 1px solid var(--border); color: var(--muted); border-radius: 5px; padding: 2px 8px; cursor: pointer; font-size: 11px; }
  .copy-btn:hover { color: var(--text); border-color: #46536b; }
  .code-block pre { padding: 12px; overflow-x: auto; font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace; font-size: 12.5px; line-height: 1.5; }

  .telemetry {
    font-size: 11.5px; color: var(--muted); padding-left: 4px;
    font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace;
  }

  .empty { margin: auto; text-align: center; color: var(--muted); max-width: 480px; }
  .empty h2 { color: var(--text); font-size: 20px; margin-bottom: 8px; }

  /* Composer */
  .composer-wrap { padding: 12px 20px 18px; border-top: 1px solid var(--border); background: var(--panel); }
  .composer {
    max-width: 860px; margin: 0 auto; display: flex; align-items: flex-end; gap: 10px;
    background: var(--bg); border: 1px solid var(--border); border-radius: 14px; padding: 8px 10px;
  }
  .composer:focus-within { border-color: #3a4f7a; }
  #prompt {
    flex: 1; background: transparent; border: 0; color: var(--text); outline: none;
    resize: none; max-height: 180px; min-height: 24px; line-height: 1.5; font-size: 14px; font-family: inherit;
  }
  #sendBtn {
    border: 0; border-radius: 9px; padding: 8px 16px; font-weight: 600; cursor: pointer;
    background: var(--accent); color: #fff; white-space: nowrap;
  }
  #sendBtn:hover { background: var(--accent-2); }
  #sendBtn.stop { background: var(--red); }

  /* Toast */
  #toast {
    position: fixed; bottom: 86px; left: 50%; transform: translateX(-50%);
    background: #1a2230; border: 1px solid #35435c; color: var(--text);
    padding: 8px 14px; border-radius: 9px; font-size: 12.5px; opacity: 0; pointer-events: none; transition: opacity .2s;
  }
  #toast.show { opacity: 1; }
</style>
</head>
<body>
  <header class="hud">
    <button class="btn-icon" id="toggleSide" title="Toggle Settings">⚙</button>
    <div class="brand"><span class="dot"></span>Qwen4-35B-A3B</div>
    <div class="badges">
      <span class="badge">Drafter <b id="bDrafter">DFlash2</b></span>
      <span class="badge kv-pill fp16" id="bKv">FP16 Lossless</span>
      <span class="badge">VRAM <b id="bVram">--</b></span>
      <span class="badge">HotCache <b id="bHot">--</b></span>
      <span class="badge">Ctx <b id="bCtx">0/8192</b> <span class="ctx-bar"><span class="ctx-fill" id="ctxFill"></span></span></span>
    </div>
    <button class="btn-icon" id="newChatBtn">+ New Chat</button>
  </header>

  <div class="main">
    <aside class="sidebar" id="sidebar">
      <div>
        <div class="sec-title">KV Cache Format (Live)</div>
        <div class="seg">
          <button id="kvFp16" class="active fp16">FP16 (Lossless)</button>
          <button id="kvK8v4">k8v4 (-95 MiB)</button>
        </div>
        <div class="hint">Switching reallocates QSA KV slabs live and auto-rebuilds HotCache (+~66 experts in k8v4). Resets conversation state.</div>
      </div>

      <div>
        <div class="slider-row" style="margin-bottom:4px">
          <div class="slider-head"><span>Context Window</span><b id="valCtx">8K · 160 MiB</b></div>
          <input type="range" id="rngCtx" min="0" max="4" step="1" value="0" />
        </div>
        <div class="hint" id="ctxHint">8K–32K support FP16 or k8v4. 64K–128K auto-switch to k8v4 on 6 GB VRAM (128K uses 0 HotCache experts).</div>
      </div>

      <div>
        <div class="sec-title">Reasoning Effort</div>
        <div class="seg seg-3">
          <button data-eff="off">Off</button>
          <button data-eff="low">Low</button>
          <button data-eff="high" class="active">High</button>
        </div>
      </div>

      <div>
        <div class="sec-title">Speculative Decoding</div>
        <div class="toggle-row">
          <label for="chkTree">2-Branch Tree (T&gt;0)<small>Lossless dual-candidate verify</small></label>
          <input type="checkbox" id="chkTree" checked />
        </div>
        <div class="toggle-row">
          <label for="chkTurbo">Turbo (TailSkip-M1)<small>Approx rank-7 m=1 skip</small></label>
          <input type="checkbox" id="chkTurbo" />
        </div>
      </div>

      <div>
        <div class="sec-title">Sampling</div>
        <div class="slider-row">
          <div class="slider-head"><span>Temperature</span><b id="valTemp">0.60</b></div>
          <input type="range" id="rngTemp" min="0" max="1.2" step="0.05" value="0.6" />
        </div>
        <div class="slider-row">
          <div class="slider-head"><span>Max Tokens</span><b id="valMax">2048</b></div>
          <input type="range" id="rngMax" min="256" max="4096" step="128" value="2048" />
        </div>
      </div>

      <div>
        <div class="sec-title">System Prompt (Optional)</div>
        <textarea class="sys" id="sysPrompt" placeholder="Optional system instructions..."></textarea>
      </div>

      <button class="btn-primary" id="saveHotBtn">💾 Save HotCache Profile</button>
    </aside>

    <section class="chat-wrap">
      <div class="messages" id="messages">
        <div class="empty" id="emptyState">
          <h2>Qwen4-35B-A3B Local Engine</h2>
          <p>Native C++20 · CUDA Graphs · Multi-Turn Prefix Survival<br>Strictly lossless FP16 KV default — switch to k8v4 live anytime.</p>
        </div>
      </div>
      <div class="composer-wrap">
        <div class="composer">
          <textarea id="prompt" rows="1" placeholder="Message Qwen4-35B-A3B... (Enter to send, Shift+Enter for newline)"></textarea>
          <button id="sendBtn">Send</button>
        </div>
      </div>
    </section>
  </div>

  <div id="toast"></div>

<script>
const $ = id => document.getElementById(id);
let history = [];
let effort = "high";
let streaming = false;
let abortCtrl = null;

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => t.classList.remove("show"), 2600);
}

const CTX_STEPS = [8192, 16384, 32768, 65536, 131072];
function ctxLabel(ctx, isK8) {
  const k = Math.round(ctx / 1024);
  if (ctx >= 131072) return `${k}K (k8v4, 0 hot)`;
  if (ctx > 32768 || isK8) return `${k}K (k8v4)`;
  const mib = Math.round(k * 20);
  return `${k}K · ${mib} MiB`;
}

function updateHud(s) {
  if (!s) return;
  $("bDrafter").textContent = s.drafter || "DFlash2";
  const isK8 = s.kv_format === "k8v4";
  const kvEl = $("bKv");
  kvEl.textContent = isK8 ? "k8v4 Quantized" : "FP16 Lossless";
  kvEl.className = "badge kv-pill " + (isK8 ? "k8v4" : "fp16");
  $("kvFp16").className = !isK8 ? "active fp16" : "";
  $("kvK8v4").className = isK8 ? "active k8v4" : "";
  if (typeof s.vram_free_gib === "number") {
    $("bVram").textContent = s.vram_free_gib.toFixed(2) + " GiB free";
  }
  if (typeof s.hot_experts === "number") {
    $("bHot").textContent = s.hot_experts + " exps";
  }
  const used = s.ctx_used || 0, max = s.ctx_max || 8192;
  $("bCtx").textContent = `${used}/${max}`;
  $("ctxFill").style.width = Math.min(100, (100 * used / Math.max(1, max))).toFixed(1) + "%";
  const idx = CTX_STEPS.indexOf(max);
  if (idx >= 0 && document.activeElement !== $("rngCtx")) $("rngCtx").value = String(idx);
  $("valCtx").textContent = ctxLabel(max, isK8);
  if (typeof s.tree === "boolean") $("chkTree").checked = s.tree;
  if (typeof s.turbo === "boolean") $("chkTurbo").checked = s.turbo;
}

async function fetchStats() {
  try {
    const r = await fetch("/v1/stats");
    if (r.ok) updateHud(await r.json());
  } catch {}
}

function escHtml(s) {
  return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function renderMd(src) {
  const parts = src.split("```");
  let html = "";
  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 1) {
      const nl = parts[i].indexOf("\n");
      const lang = nl >= 0 ? parts[i].slice(0, nl).trim() : "";
      const code = nl >= 0 ? parts[i].slice(nl + 1) : parts[i];
      html += `<div class="code-block"><div class="code-head"><span>${escHtml(lang || "code")}</span><button class="copy-btn" onclick="copyCode(this)">Copy</button></div><pre><code>${escHtml(code)}</code></pre></div>`;
    } else {
      let t = escHtml(parts[i]);
      t = t.replace(/^### (.*)$/gm, "<h3>$1</h3>")
           .replace(/^## (.*)$/gm, "<h2>$1</h2>")
           .replace(/^# (.*)$/gm, "<h1>$1</h1>")
           .replace(/`([^`\n]+)`/g, '<code class="inline">$1</code>')
           .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
           .replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
      const paras = t.split(/\n{2,}/);
      for (const p of paras) {
        if (!p.trim()) continue;
        if (/^<h[1-3]>/.test(p.trim())) html += p;
        else if (/^[-*] /m.test(p)) {
          const items = p.split("\n").map(l => l.startsWith("- ") || l.startsWith("* ") ? `<li>${l.slice(2)}</li>` : l).join("");
          html += `<ul>${items}</ul>`;
        } else {
          html += `<p>${p.replace(/\n/g,"<br>")}</p>`;
        }
      }
    }
  }
  return html;
}

window.copyCode = btn => {
  const code = btn.closest(".code-block").querySelector("code").innerText;
  navigator.clipboard.writeText(code).then(() => {
    btn.textContent = "Copied!";
    setTimeout(() => btn.textContent = "Copy", 1400);
  });
};

function clearChatDom() {
  history = [];
  $("messages").innerHTML = `<div class="empty" id="emptyState"><h2>Qwen4-35B-A3B Local Engine</h2><p>Conversation cleared. Ready for your next prompt.</p></div>`;
}

async function control(payload, msgOk) {
  try {
    const r = await fetch("/v1/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const j = await r.json();
    updateHud(j);
    if (j.state_reset) clearChatDom();
    if (msgOk) toast(msgOk(j));
  } catch (e) {
    toast("Control request failed");
  }
}

$("toggleSide").onclick = () => $("sidebar").classList.toggle("collapsed");
$("newChatBtn").onclick = () => control({ action: "reset" }, () => "Started new chat (ctx=0)");
$("kvFp16").onclick = () => control({ action: "set", kv_format: "fp16" }, j => {
  if (j.error) return j.error;
  return j.auto_ctx_cap
    ? `Switched to FP16 (capped ctx to ${j.auto_ctx_cap/1024}K for 6 GB VRAM)`
    : `Switched to FP16 Lossless (HotCache ${j.hot_experts} exps, ${j.vram_free_gib.toFixed(2)} GiB free)`;
});
$("kvK8v4").onclick = () => control({ action: "set", kv_format: "k8v4" }, j => j.error ? j.error : `Switched to k8v4 Quantized (HotCache ${j.hot_experts} exps, ${j.vram_free_gib.toFixed(2)} GiB free)`);
$("rngCtx").oninput = e => {
  const ctx = CTX_STEPS[parseInt(e.target.value, 10)] || 8192;
  const isK8 = $("kvK8v4").classList.contains("active") || ctx > 32768;
  $("valCtx").textContent = ctxLabel(ctx, isK8);
};
$("rngCtx").onchange = e => {
  const ctx = CTX_STEPS[parseInt(e.target.value, 10)] || 8192;
  $("valCtx").textContent = "Reallocating KV...";
  control({ action: "set", ctx_max: ctx }, j => {
    if (j.error) return j.error;
    const base = `Context set to ${Math.round(j.ctx_max/1024)}K (${(j.kv_format||"fp16").toUpperCase()}, ${j.hot_experts} hot, ${j.vram_free_gib.toFixed(2)} GiB free)`;
    return j.auto_k8v4 ? `${base} — auto-switched to k8v4` : base;
  });
};
$("chkTree").onchange = e => control({ action: "set", tree: e.target.checked }, () => `2-Branch Tree: ${e.target.checked ? "ON" : "OFF"}`);
$("chkTurbo").onchange = e => control({ action: "set", turbo: e.target.checked }, () => `Turbo TailSkip-M1: ${e.target.checked ? "ON" : "OFF"}`);
$("saveHotBtn").onclick = () => control({ action: "savehot" }, j => j.ok ? `Saved HotCache profile (${j.hot_experts} exps)` : "Failed to save HotCache profile");

$("rngTemp").oninput = e => $("valTemp").textContent = parseFloat(e.target.value).toFixed(2);
$("rngMax").oninput = e => $("valMax").textContent = e.target.value;

document.querySelectorAll("[data-eff]").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("[data-eff]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    effort = btn.dataset.eff;
  };
});

const promptEl = $("prompt");
promptEl.addEventListener("input", () => {
  promptEl.style.height = "auto";
  promptEl.style.height = Math.min(180, promptEl.scrollHeight) + "px";
});
promptEl.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!streaming) sendMessage();
  }
});
$("sendBtn").onclick = () => {
  if (streaming) stopGeneration();
  else sendMessage();
};

async function stopGeneration() {
  try { await fetch("/v1/stop", { method: "POST" }); } catch {}
  if (abortCtrl) abortCtrl.abort();
}

async function sendMessage() {
  const text = promptEl.value.trim();
  if (!text) return;
  promptEl.value = "";
  promptEl.style.height = "auto";
  const empty = $("emptyState");
  if (empty) empty.remove();

  const msgsDiv = $("messages");
  const uEl = document.createElement("div");
  uEl.className = "msg user";
  uEl.innerHTML = `<div class="bubble">${escHtml(text)}</div>`;
  msgsDiv.appendChild(uEl);

  const aEl = document.createElement("div");
  aEl.className = "msg assistant";
  aEl.innerHTML = `<div class="bubble"><div class="think-slot"></div><div class="md"></div></div><div class="telemetry"></div>`;
  msgsDiv.appendChild(aEl);
  msgsDiv.scrollTop = msgsDiv.scrollHeight;

  const thinkSlot = aEl.querySelector(".think-slot");
  const mdEl = aEl.querySelector(".md");
  const telEl = aEl.querySelector(".telemetry");

  const reqMessages = [];
  const sys = $("sysPrompt").value.trim();
  if (sys) reqMessages.push({ role: "system", content: sys });
  for (const h of history) reqMessages.push(h);
  reqMessages.push({ role: "user", content: text });
  history.push({ role: "user", content: text });

  streaming = true;
  abortCtrl = new AbortController();
  const btn = $("sendBtn");
  btn.textContent = "Stop";
  btn.classList.add("stop");

  let reasoning = "";
  let content = "";
  let thinkDetails = null;
  let thinkBody = null;
  let thinkSummary = null;

  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: abortCtrl.signal,
      body: JSON.stringify({
        model: "qwen4-35b-a3b",
        messages: reqMessages,
        stream: true,
        temperature: parseFloat($("rngTemp").value),
        top_p: 0.95,
        top_k: 20,
        max_tokens: parseInt($("rngMax").value, 10),
        reasoning_effort: effort
      })
    });
    if (!resp.ok) {
      let errMsg = `HTTP ${resp.status}`;
      try {
        const ej = await resp.json();
        if (ej && ej.error) errMsg = ej.error.message || (typeof ej.error === "string" ? ej.error : errMsg);
      } catch {}
      history.pop();
      mdEl.innerHTML = `<p style="color:#f87171">${escHtml(errMsg)}</p>`;
      toast(errMsg);
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const data = line.slice(6).trim();
        if (data === "[DONE]") continue;
        let obj;
        try { obj = JSON.parse(data); } catch { continue; }
        const delta = obj.choices && obj.choices[0] && obj.choices[0].delta;
        if (delta) {
          if (delta.reasoning_content) {
            if (!thinkDetails) {
              thinkDetails = document.createElement("details");
              thinkDetails.className = "think";
              thinkDetails.open = true;
              thinkDetails.innerHTML = `<summary><span class="pulse"></span>Thinking...</summary><div class="think-body"></div>`;
              thinkSlot.appendChild(thinkDetails);
              thinkSummary = thinkDetails.querySelector("summary");
              thinkBody = thinkDetails.querySelector(".think-body");
            }
            reasoning += delta.reasoning_content;
            thinkBody.textContent = reasoning;
            thinkBody.scrollTop = thinkBody.scrollHeight;
          }
          if (delta.content) {
            if (thinkDetails && thinkDetails.open && !content) {
              thinkSummary.textContent = "Reasoning trace";
              thinkDetails.open = false;
            }
            content += delta.content;
            mdEl.innerHTML = renderMd(content);
          }
        }
        if (obj.x_qwen4_stats) {
          const st = obj.x_qwen4_stats;
          updateHud(st);
          const pf = st.prefix_reused ? `${st.prefill_ms.toFixed(0)}ms (cached)` : `${st.prefill_ms.toFixed(0)}ms`;
          telEl.textContent = `${st.tok_per_sec.toFixed(1)} tok/s · ${st.ms_per_round.toFixed(1)} ms/rnd · ${st.accept_pct.toFixed(0)}% accept · b2=${st.b2_rescues} · hot ${st.hot_l0_23_pct.toFixed(0)}%/${st.hot_l24_39_pct.toFixed(0)}% · ${(st.kv_format||"fp16").toUpperCase()} · prefill ${pf}`;
        }
        msgsDiv.scrollTop = msgsDiv.scrollHeight;
      }
    }
    if (thinkDetails && thinkSummary) thinkSummary.textContent = "Reasoning trace";
    if (content) history.push({ role: "assistant", content });
  } catch (e) {
    if (e.name !== "AbortError") telEl.textContent = "Stream error: " + e.message;
  } finally {
    streaming = false;
    abortCtrl = null;
    btn.textContent = "Send";
    btn.classList.remove("stop");
    fetchStats();
  }
}

fetchStats();
</script>
</body>
</html>
)QWEN4_UI";

} // namespace qwen4
