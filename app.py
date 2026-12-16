from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from chat import ByteStreamDecoder, load_model_and_tokenizer, select_device


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    history: list[dict[str, str]] = Field(default_factory=list)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int = Field(default=50, ge=0, le=4096)
    top_p: float = Field(default=0.95, ge=0.05, le=1.0)
    max_tokens: int = Field(default=220, ge=1, le=1024)
    seed: Optional[int] = None


UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>yuki.ai - Local Transformer</title>
  <style>
    :root {
      --bg: #090b10;
      --bg-elev: #111520;
      --bg-card: #151a28;
      --bg-hover: #1c2335;
      --border: #232b3e;
      --border-strong: #313c57;
      --text: #eef2ff;
      --text-dim: #9aa5c4;
      --text-muted: #667292;
      --accent: #8b7cf6;
      --accent-2: #5eead4;
      --accent-glow: rgba(139, 124, 246, 0.22);
      --danger: #f87171;
      --ok: #34d399;
      --radius: 14px;
      --radius-sm: 9px;
      --font-sans: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      --font-mono: "JetBrains Mono", "Cascadia Code", Consolas, ui-monospace, monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body { height: 100%; background: var(--bg); color: var(--text); font-family: var(--font-sans); }

    body {
      display: flex;
      flex-direction: column;
      overflow: hidden;
      background-image:
        radial-gradient(ellipse 60% 45% at 15% -10%, rgba(139, 124, 246, 0.14), transparent 65%),
        radial-gradient(ellipse 45% 40% at 90% 0%, rgba(94, 234, 212, 0.08), transparent 60%);
    }

    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 13px 22px;
      border-bottom: 1px solid var(--border);
      background: rgba(9, 11, 16, 0.85);
      backdrop-filter: blur(12px);
      z-index: 20;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 11px;
    }

    .brand-mark {
      width: 34px;
      height: 34px;
      border-radius: 10px;
      background: linear-gradient(135deg, var(--accent), #4f46e5 60%, #0d9488);
      display: grid;
      place-items: center;
      font-weight: 800;
      font-size: 16px;
      color: #fff;
      box-shadow: 0 0 22px var(--accent-glow);
      letter-spacing: -0.04em;
    }

    .brand-title {
      font-size: 17px;
      font-weight: 700;
      letter-spacing: -0.02em;
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .brand-dot { color: var(--accent-2); }

    .badge {
      font-size: 11px;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 999px;
      background: rgba(139, 124, 246, 0.14);
      border: 1px solid rgba(139, 124, 246, 0.32);
      color: #c4b5fd;
      letter-spacing: 0.02em;
    }

    .header-meta {
      display: flex;
      align-items: center;
      gap: 12px;
      font-size: 12px;
      color: var(--text-dim);
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 11px;
      border-radius: 999px;
      background: var(--bg-elev);
      border: 1px solid var(--border);
      font-family: var(--font-mono);
      font-size: 11.5px;
    }

    .status-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--ok);
      box-shadow: 0 0 8px rgba(52, 211, 153, 0.7);
    }

    .btn {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--bg-card);
      color: var(--text);
      border-radius: var(--radius-sm);
      padding: 7px 13px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: background 0.15s, border-color 0.15s, transform 0.08s;
    }
    .btn:hover { background: var(--bg-hover); border-color: var(--border-strong); }
    .btn:active { transform: translateY(1px); }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }

    .btn-primary {
      background: linear-gradient(135deg, var(--accent), #6d5ce7);
      border-color: transparent;
      color: #fff;
      box-shadow: 0 4px 16px var(--accent-glow);
    }
    .btn-primary:hover { background: linear-gradient(135deg, #9a8cf8, #7b6af0); border-color: transparent; }

    .btn-danger {
      background: rgba(248, 113, 113, 0.12);
      border-color: rgba(248, 113, 113, 0.38);
      color: #fca5a5;
    }
    .btn-danger:hover { background: rgba(248, 113, 113, 0.2); }

    .workspace {
      flex: 1;
      display: grid;
      grid-template-columns: 1fr 310px;
      min-height: 0;
    }

    @media (max-width: 900px) {
      .workspace { grid-template-columns: 1fr; }
      aside { display: none; }
      aside.open {
        display: flex;
        position: fixed;
        right: 0;
        top: 61px;
        bottom: 0;
        width: 300px;
        z-index: 30;
        box-shadow: -12px 0 32px rgba(0, 0, 0, 0.55);
      }
    }

    main {
      display: flex;
      flex-direction: column;
      min-height: 0;
      position: relative;
    }

    .chat-scroll {
      flex: 1;
      overflow-y: auto;
      padding: 26px 22px 18px;
      scroll-behavior: smooth;
    }

    .chat-inner {
      max-width: 820px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }

    .empty-state {
      margin: 7vh auto 0;
      text-align: center;
      max-width: 560px;
      padding: 28px 24px;
      border-radius: 18px;
      border: 1px solid var(--border);
      background: linear-gradient(180deg, rgba(21, 26, 40, 0.72), rgba(17, 21, 32, 0.45));
    }

    .empty-state h2 {
      font-size: 24px;
      font-weight: 700;
      letter-spacing: -0.025em;
      margin-bottom: 8px;
    }

    .empty-state p {
      font-size: 13.5px;
      color: var(--text-dim);
      line-height: 1.55;
      margin-bottom: 18px;
    }

    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      justify-content: center;
    }

    .chip {
      border: 1px solid var(--border);
      background: var(--bg-elev);
      color: var(--text-dim);
      padding: 7px 12px;
      border-radius: 999px;
      font-size: 12.5px;
      cursor: pointer;
      transition: all 0.15s;
    }
    .chip:hover {
      color: var(--text);
      border-color: var(--accent);
      background: rgba(139, 124, 246, 0.1);
    }

    .msg {
      display: flex;
      flex-direction: column;
      gap: 6px;
      animation: fadeIn 0.16s ease-out;
    }

    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(4px); }
      to { opacity: 1; transform: translateY(0); }
    }

    .msg-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 11.5px;
      color: var(--text-muted);
      padding: 0 4px;
    }

    .msg-role {
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      font-size: 11px;
    }
    .msg.user .msg-role { color: #93c5fd; }
    .msg.assistant .msg-role { color: var(--accent-2); }

    .msg-actions {
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .msg-stats {
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--text-muted);
    }

    .icon-btn {
      background: transparent;
      border: 1px solid transparent;
      color: var(--text-muted);
      border-radius: 6px;
      padding: 2px 7px;
      font-size: 11px;
      cursor: pointer;
    }
    .icon-btn:hover { color: var(--text); border-color: var(--border); background: var(--bg-elev); }

    .msg-bubble {
      padding: 14px 17px;
      border-radius: var(--radius);
      line-height: 1.65;
      font-size: 14.5px;
      white-space: pre-wrap;
      word-wrap: break-word;
    }

    .msg.user .msg-bubble {
      background: #171f33;
      border: 1px solid #263351;
    }

    .msg.assistant .msg-bubble {
      background: var(--bg-card);
      border: 1px solid var(--border);
    }

    .cursor {
      display: inline-block;
      width: 7px;
      height: 15px;
      background: var(--accent-2);
      margin-left: 3px;
      vertical-align: -2px;
      border-radius: 1px;
      animation: blink 0.85s steps(2) infinite;
    }
    @keyframes blink { 50% { opacity: 0; } }

    .composer-wrap {
      padding: 12px 22px 18px;
      border-top: 1px solid var(--border);
      background: linear-gradient(180deg, rgba(9, 11, 16, 0.2), rgba(9, 11, 16, 0.95));
    }

    .composer {
      max-width: 820px;
      margin: 0 auto;
      display: flex;
      align-items: flex-end;
      gap: 10px;
      background: var(--bg-card);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius);
      padding: 10px 12px;
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    .composer:focus-within {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px var(--accent-glow);
    }

    textarea {
      flex: 1;
      background: transparent;
      border: none;
      outline: none;
      color: var(--text);
      font-family: var(--font-sans);
      font-size: 14.5px;
      line-height: 1.5;
      resize: none;
      max-height: 180px;
      min-height: 24px;
      padding: 3px 4px;
    }
    textarea::placeholder { color: var(--text-muted); }

    .composer-hint {
      max-width: 820px;
      margin: 7px auto 0;
      display: flex;
      justify-content: space-between;
      font-size: 11.5px;
      color: var(--text-muted);
    }

    aside {
      border-left: 1px solid var(--border);
      background: rgba(13, 17, 26, 0.72);
      padding: 18px 18px 20px;
      display: flex;
      flex-direction: column;
      gap: 18px;
      overflow-y: auto;
    }

    .panel-title {
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-muted);
      margin-bottom: 2px;
    }

    .control {
      display: flex;
      flex-direction: column;
      gap: 7px;
    }

    .control-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 13px;
    }

    .control-row label { color: var(--text-dim); font-weight: 500; }
    .control-val {
      font-family: var(--font-mono);
      font-size: 12px;
      color: var(--accent-2);
      background: var(--bg-elev);
      border: 1px solid var(--border);
      padding: 2px 7px;
      border-radius: 6px;
      min-width: 48px;
      text-align: center;
    }

    .control-help {
      font-size: 11.5px;
      color: var(--text-muted);
      line-height: 1.4;
    }

    input[type="range"] {
      -webkit-appearance: none;
      appearance: none;
      width: 100%;
      height: 5px;
      border-radius: 999px;
      background: var(--border-strong);
      outline: none;
    }
    input[type="range"]::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 15px;
      height: 15px;
      border-radius: 50%;
      background: var(--accent);
      border: 2px solid #eef2ff;
      cursor: pointer;
      box-shadow: 0 0 10px var(--accent-glow);
    }

    .divider { height: 1px; background: var(--border); }

    .preset-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 7px;
    }

    .info-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
      font-size: 12px;
      font-family: var(--font-mono);
      color: var(--text-dim);
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 11px 12px;
    }

    .info-item {
      display: flex;
      justify-content: space-between;
      gap: 8px;
    }
    .info-item span:first-child { color: var(--text-muted); }

    .toggle-sidebar-btn { display: none; }
    @media (max-width: 900px) { .toggle-sidebar-btn { display: inline-flex; } }

    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #263046; border-radius: 999px; }
    ::-webkit-scrollbar-thumb:hover { background: #374566; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-mark">Y</div>
      <div class="brand-title">yuki<span class="brand-dot">.ai</span> <span class="badge">LOCAL</span></div>
    </div>
    <div class="header-meta">
      <div class="status-pill" id="statusPill">
        <span class="status-dot"></span>
        <span id="statusText">ready</span>
      </div>
      <button class="btn" id="newChatBtn" title="Clear conversation and reset context">
        + New Chat / Reset
      </button>
      <button class="btn toggle-sidebar-btn" id="toggleSidebarBtn">Controls</button>
    </div>
  </header>

  <div class="workspace">
    <main>
      <div class="chat-scroll" id="chatScroll">
        <div class="chat-inner" id="chatInner">
          <div class="empty-state" id="emptyState">
            <h2>yuki.ai</h2>
            <p>
              100% offline 43.3M-parameter decoder-only Transformer (RoPE, RMSNorm, SwiGLU, KV-cached streaming)
              running locally on your own hardware. Type a story starter or prompt below.
            </p>
            <div class="chips">
              <button class="chip" data-prompt="Once upon a time, a little fox named Milo found a glowing key in the forest.">Milo &amp; the glowing key</button>
              <button class="chip" data-prompt="Lily and her dog Max walked to the park on a sunny morning.">Lily &amp; Max at the park</button>
              <button class="chip" data-prompt="Once upon a time, there was a tiny robot who wanted to learn how to bake a cake.">Tiny robot baker</button>
              <button class="chip" data-prompt="One rainy afternoon, Ben heard a soft tapping sound on his bedroom window.">Rainy afternoon mystery</button>
            </div>
          </div>
        </div>
      </div>

      <div class="composer-wrap">
        <div class="composer">
          <textarea
            id="promptInput"
            rows="1"
            placeholder="Write a story prompt or ask yuki.ai to continue..."
            autofocus
          ></textarea>
          <button class="btn btn-primary" id="sendBtn">Send</button>
          <button class="btn btn-danger" id="stopBtn" style="display:none;">Stop</button>
        </div>
        <div class="composer-hint">
          <span>Enter to send &middot; Shift+Enter for new line</span>
          <span id="ctxHint">KV cache active &middot; 512-token window</span>
        </div>
      </div>
    </main>

    <aside id="sidebar">
      <div class="panel-title">Sampling Parameters</div>

      <div class="control">
        <div class="control-row">
          <label for="tempSlider">Temperature</label>
          <span class="control-val" id="tempVal">0.80</span>
        </div>
        <input type="range" id="tempSlider" min="0" max="1.5" step="0.05" value="0.8" />
        <div class="control-help">Lower = focused &amp; deterministic (0.0 = greedy). Higher = more creative.</div>
      </div>

      <div class="control">
        <div class="control-row">
          <label for="topkSlider">Top-K</label>
          <span class="control-val" id="topkVal">50</span>
        </div>
        <input type="range" id="topkSlider" min="0" max="200" step="5" value="50" />
        <div class="control-help">Sample only from the K most likely next tokens (0 = off).</div>
      </div>

      <div class="control">
        <div class="control-row">
          <label for="toppSlider">Top-P (Nucleus)</label>
          <span class="control-val" id="toppVal">0.95</span>
        </div>
        <input type="range" id="toppSlider" min="0.1" max="1.0" step="0.05" value="0.95" />
        <div class="control-help">Keep smallest token set with cumulative probability &ge; P (1.0 = off).</div>
      </div>

      <div class="control">
        <div class="control-row">
          <label for="maxTokSlider">Max Tokens</label>
          <span class="control-val" id="maxTokVal">220</span>
        </div>
        <input type="range" id="maxTokSlider" min="32" max="512" step="16" value="220" />
        <div class="control-help">Maximum number of new tokens generated per response.</div>
      </div>

      <div class="divider"></div>

      <div class="panel-title">Presets</div>
      <div class="preset-grid">
        <button class="btn" data-preset="balanced">Balanced</button>
        <button class="btn" data-preset="creative">Creative</button>
        <button class="btn" data-preset="focused">Focused</button>
        <button class="btn" data-preset="greedy">Greedy</button>
      </div>

      <div class="divider"></div>

      <div class="panel-title">Model Runtime</div>
      <div class="info-list" id="modelInfo">
        <div class="info-item"><span>Checkpoint</span><span id="infoCkpt">...</span></div>
        <div class="info-item"><span>Params</span><span id="infoParams">...</span></div>
        <div class="info-item"><span>Device</span><span id="infoDevice">...</span></div>
        <div class="info-item"><span>Precision</span><span id="infoDtype">...</span></div>
        <div class="info-item"><span>Val Loss</span><span id="infoLoss">...</span></div>
      </div>
    </aside>
  </div>

  <script>
    const chatScroll = document.getElementById("chatScroll");
    const chatInner = document.getElementById("chatInner");
    const emptyState = document.getElementById("emptyState");
    const promptInput = document.getElementById("promptInput");
    const sendBtn = document.getElementById("sendBtn");
    const stopBtn = document.getElementById("stopBtn");
    const newChatBtn = document.getElementById("newChatBtn");
    const statusText = document.getElementById("statusText");
    const sidebar = document.getElementById("sidebar");
    const toggleSidebarBtn = document.getElementById("toggleSidebarBtn");

    const tempSlider = document.getElementById("tempSlider");
    const topkSlider = document.getElementById("topkSlider");
    const toppSlider = document.getElementById("toppSlider");
    const maxTokSlider = document.getElementById("maxTokSlider");
    const tempVal = document.getElementById("tempVal");
    const topkVal = document.getElementById("topkVal");
    const toppVal = document.getElementById("toppVal");
    const maxTokVal = document.getElementById("maxTokVal");

    let history = [];
    let abortController = null;
    let generating = false;

    function syncSliderLabels() {
      tempVal.textContent = Number(tempSlider.value).toFixed(2);
      topkVal.textContent = topkSlider.value === "0" ? "off" : topkSlider.value;
      toppVal.textContent = Number(toppSlider.value).toFixed(2);
      maxTokVal.textContent = maxTokSlider.value;
    }
    [tempSlider, topkSlider, toppSlider, maxTokSlider].forEach(el => el.addEventListener("input", syncSliderLabels));
    syncSliderLabels();

    const PRESETS = {
      balanced: { temp: 0.8, topk: 50, topp: 0.95, max: 220 },
      creative: { temp: 1.05, topk: 80, topp: 0.97, max: 280 },
      focused:  { temp: 0.55, topk: 30, topp: 0.88, max: 200 },
      greedy:   { temp: 0.0, topk: 0,  topp: 1.0,  max: 200 },
    };
    document.querySelectorAll("[data-preset]").forEach(btn => {
      btn.addEventListener("click", () => {
        const p = PRESETS[btn.dataset.preset];
        tempSlider.value = p.temp;
        topkSlider.value = p.topk;
        toppSlider.value = p.topp;
        maxTokSlider.value = p.max;
        syncSliderLabels();
      });
    });

    toggleSidebarBtn.addEventListener("click", () => sidebar.classList.toggle("open"));

    promptInput.addEventListener("input", () => {
      promptInput.style.height = "auto";
      promptInput.style.height = Math.min(promptInput.scrollHeight, 180) + "px";
    });

    promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!generating) sendPrompt();
      }
    });

    sendBtn.addEventListener("click", () => sendPrompt());
    stopBtn.addEventListener("click", () => {
      if (abortController) abortController.abort();
    });

    function resetChat() {
      if (abortController) abortController.abort();
      history = [];
      chatInner.innerHTML = "";
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.id = "emptyState";
      empty.innerHTML = emptyState.outerHTML
        ? document.getElementById("emptyState")?.outerHTML || emptyStateHTML
        : emptyStateHTML;
      chatInner.appendChild(empty);
      bindChips();
      statusText.textContent = "ready";
    }
    const emptyStateHTML = emptyState.outerHTML;
    newChatBtn.addEventListener("click", resetChat);

    function bindChips() {
      document.querySelectorAll(".chip").forEach(chip => {
        chip.addEventListener("click", () => {
          promptInput.value = chip.dataset.prompt;
          promptInput.dispatchEvent(new Event("input"));
          promptInput.focus();
        });
      });
    }
    bindChips();

    function appendMessage(role, text) {
      const es = document.getElementById("emptyState");
      if (es) es.remove();

      const wrap = document.createElement("div");
      wrap.className = "msg " + role;

      const head = document.createElement("div");
      head.className = "msg-head";

      const roleEl = document.createElement("span");
      roleEl.className = "msg-role";
      roleEl.textContent = role === "user" ? "You" : "yuki.ai";

      const actions = document.createElement("div");
      actions.className = "msg-actions";

      const stats = document.createElement("span");
      stats.className = "msg-stats";
      actions.appendChild(stats);

      if (role === "assistant") {
        const copyBtn = document.createElement("button");
        copyBtn.className = "icon-btn";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", () => {
          navigator.clipboard.writeText(bubble.textContent).then(() => {
            copyBtn.textContent = "Copied";
            setTimeout(() => (copyBtn.textContent = "Copy"), 1200);
          });
        });
        actions.appendChild(copyBtn);
      }

      head.appendChild(roleEl);
      head.appendChild(actions);

      const bubble = document.createElement("div");
      bubble.className = "msg-bubble";
      bubble.textContent = text;

      wrap.appendChild(head);
      wrap.appendChild(bubble);
      chatInner.appendChild(wrap);
      chatScroll.scrollTop = chatScroll.scrollHeight;

      return { wrap, bubble, stats };
    }

    async function sendPrompt() {
      const prompt = promptInput.value.trim();
      if (!prompt || generating) return;

      const turnHistory = history.slice(-8);
      appendMessage("user", prompt);
      promptInput.value = "";
      promptInput.style.height = "auto";

      generating = true;
      sendBtn.style.display = "none";
      stopBtn.style.display = "inline-flex";
      statusText.textContent = "streaming...";

      const { bubble, stats } = appendMessage("assistant", "");
      const cursor = document.createElement("span");
      cursor.className = "cursor";
      bubble.appendChild(cursor);

      abortController = new AbortController();
      let outputText = "";
      let aborted = false;

      try {
        const res = await fetch("/api/generate/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: abortController.signal,
          body: JSON.stringify({
            prompt,
            history: turnHistory,
            temperature: Number(tempSlider.value),
            top_k: Number(topkSlider.value),
            top_p: Number(toppSlider.value),
            max_tokens: Number(maxTokSlider.value),
          }),
        });

        if (!res.ok) {
          const err = await res.text();
          throw new Error(err || ("HTTP " + res.status));
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let sseBuf = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          sseBuf += decoder.decode(value, { stream: true });

          const lines = sseBuf.split("\n\n");
          sseBuf = lines.pop();

          for (const block of lines) {
            const line = block.trim();
            if (!line.startsWith("data:")) continue;
            const evt = JSON.parse(line.slice(5).trim());

            if (evt.type === "token") {
              outputText += evt.text;
              bubble.textContent = outputText;
              bubble.appendChild(cursor);
              stats.textContent = `${evt.tokens} tok · ${evt.tok_s.toFixed(1)} tok/s`;
              chatScroll.scrollTop = chatScroll.scrollHeight;
            } else if (evt.type === "done") {
              stats.textContent = `${evt.tokens} tok · ${evt.tok_s.toFixed(1)} tok/s${evt.stopped_eos ? " · eos" : ""}`;
            } else if (evt.type === "error") {
              throw new Error(evt.message);
            }
          }
        }
      } catch (err) {
        if (err.name === "AbortError") {
          aborted = true;
          stats.textContent = "stopped";
        } else {
          outputText = `[Error: ${err.message}]`;
          bubble.textContent = outputText;
          stats.textContent = "error";
        }
      } finally {
        cursor.remove();
        if (!outputText && aborted) {
          bubble.textContent = "[generation stopped]";
        } else if (outputText && !outputText.startsWith("[Error:")) {
          history.push({ role: "user", content: prompt });
          history.push({ role: "assistant", content: outputText });
        }
        generating = false;
        abortController = null;
        sendBtn.style.display = "inline-flex";
        stopBtn.style.display = "none";
        statusText.textContent = "ready";
        promptInput.focus();
      }
    }

    fetch("/api/info")
      .then(r => r.json())
      .then(info => {
        document.getElementById("infoCkpt").textContent = info.checkpoint;
        document.getElementById("infoParams").textContent = `${(info.params / 1e6).toFixed(2)}M`;
        document.getElementById("infoDevice").textContent = info.device.toUpperCase();
        document.getElementById("infoDtype").textContent = info.dtype;
        document.getElementById("infoLoss").textContent = info.best_val_loss
          ? `${Number(info.best_val_loss).toFixed(4)} (step ${info.step})`
          : `step ${info.step}`;
        document.getElementById("ctxHint").textContent =
          `KV cache active · ${info.block_size}-token window · vocab ${info.vocab_size}`;
      })
      .catch(() => {});
  </script>
</body>
</html>
"""


class YukiEngine:
    """Async-friendly KV-cached streaming inference engine for yuki.ai."""

    def __init__(self, checkpoint_path: Path, tokenizer_path: Path, device: torch.device) -> None:
        self.model, self.tokenizer, self.info = load_model_and_tokenizer(
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
            device=device,
        )
        self.device = device
        self.amp_dtype: torch.dtype = self.info["amp_dtype"]
        self.use_amp = device.type == "cuda" and self.amp_dtype != torch.float32
        self.eos_id = self.tokenizer.token_to_id("<|eos|>")
        self.bos_id = self.tokenizer.token_to_id("<|bos|>")
        self._busy = False

    def build_prompt_ids(self, prompt: str, history: list[dict[str, str]]) -> list[int]:
        """Format optional prior story turns + current prompt into a token ID sequence."""
        parts: list[str] = []
        for turn in history:
            content = str(turn.get("content", "")).strip()
            if content:
                parts.append(content)
        parts.append(prompt.strip())
        combined = "\n\n".join(parts)
        encoded = self.tokenizer.encode(combined, add_special_tokens=False).ids
        if self.bos_id is not None:
            return [self.bos_id] + encoded
        return encoded if encoded else [0]

    @staticmethod
    def _rate(tokens: int, t_start: Optional[float]) -> float:
        if t_start is None or tokens <= 0:
            return 0.0
        return tokens / max(time.perf_counter() - t_start, 1e-6)

    async def stream_sse(self, req: GenerateRequest, raw_request: Request):
        """
        Drive single-token KV-cached generation on the main event-loop thread,
        yielding to asyncio between every token (~5-10ms) for responsive SSE
        streaming and clean client-disconnect cancellation.
        """
        while self._busy:
            if await raw_request.is_disconnected():
                return
            await asyncio.sleep(0.02)

        self._busy = True
        try:
            if req.seed is not None:
                torch.manual_seed(req.seed)
                if self.device.type == "cuda":
                    torch.cuda.manual_seed_all(req.seed)

            input_ids = self.build_prompt_ids(req.prompt, req.history)
            max_prompt_len = max(1, self.model.config.block_size - req.max_tokens)
            if len(input_ids) > max_prompt_len:
                input_ids = input_ids[-max_prompt_len:]

            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
            top_k = req.top_k if req.top_k > 0 else None
            top_p = req.top_p if 0.0 < req.top_p < 1.0 else None

            decoder = ByteStreamDecoder(self.tokenizer)
            token_count = 0
            stopped_eos = False
            cancelled = False
            t_start: Optional[float] = None

            with torch.inference_mode(), torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                past_kvs: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None
                cur_input = input_tensor
                cur_len = int(input_tensor.size(1))

                for _ in range(req.max_tokens):
                    if await raw_request.is_disconnected():
                        cancelled = True
                        break

                    logits, _, past_kvs = self.model(
                        cur_input, past_kvs=past_kvs, use_cache=True
                    )
                    next_token = self.model._sample_next_token(
                        logits[:, -1, :],
                        temperature=req.temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )
                    token_id = int(next_token.item())

                    if t_start is None:
                        t_start = time.perf_counter()

                    if self.eos_id is not None and token_id == self.eos_id:
                        stopped_eos = True
                        tail = decoder.flush()
                        if tail:
                            yield (
                                f"data: {json.dumps({'type': 'token', 'text': tail, 'tokens': token_count, 'tok_s': round(self._rate(token_count, t_start), 1)}, ensure_ascii=False)}\n\n"
                            )
                        break

                    token_count += 1
                    text = decoder.push(token_id)
                    if text:
                        yield (
                            f"data: {json.dumps({'type': 'token', 'text': text, 'tokens': token_count, 'tok_s': round(self._rate(token_count, t_start), 1)}, ensure_ascii=False)}\n\n"
                        )

                    cur_input = next_token
                    cur_len += 1
                    if cur_len >= self.model.config.block_size:
                        break

                    # Yield control back to uvicorn so SSE chunks flush immediately.
                    await asyncio.sleep(0)

                if not cancelled:
                    tail = decoder.flush()
                    if tail:
                        yield (
                            f"data: {json.dumps({'type': 'token', 'text': tail, 'tokens': token_count, 'tok_s': round(self._rate(token_count, t_start), 1)}, ensure_ascii=False)}\n\n"
                        )

            yield (
                f"data: {json.dumps({'type': 'done', 'tokens': token_count, 'tok_s': round(self._rate(token_count, t_start), 1), 'stopped_eos': stopped_eos, 'cancelled': cancelled}, ensure_ascii=False)}\n\n"
            )
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"
        finally:
            self._busy = False


def create_app(checkpoint_path: Path, tokenizer_path: Path, device: torch.device) -> FastAPI:
    engine = YukiEngine(checkpoint_path, tokenizer_path, device)

    app = FastAPI(title="yuki.ai", version="1.0.0")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=UI_HTML)

    @app.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "model_loaded": True})

    @app.get("/api/info")
    async def info() -> JSONResponse:
        cfg = engine.model.config
        val_loss = engine.info.get("best_val_loss")
        return JSONResponse(
            {
                "brand": "yuki.ai",
                "checkpoint": checkpoint_path.name,
                "params": engine.info["params"],
                "step": engine.info["step"],
                "best_val_loss": round(val_loss, 4) if isinstance(val_loss, (int, float)) else None,
                "device": str(engine.device),
                "gpu": torch.cuda.get_device_name(engine.device) if engine.device.type == "cuda" else "CPU",
                "dtype": str(engine.amp_dtype).replace("torch.", ""),
                "block_size": cfg.block_size,
                "vocab_size": cfg.vocab_size,
                "n_layers": cfg.n_layers,
                "d_model": cfg.d_model,
                "n_heads": cfg.n_heads,
            }
        )

    @app.post("/api/generate/stream")
    async def generate_stream(req: GenerateRequest, raw_request: Request) -> StreamingResponse:
        if not req.prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

        return StreamingResponse(
            engine.stream_sse(req, raw_request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def resolve_default_checkpoint(base_dir: Path) -> Path:
    """Prefer lightweight yuki_ai.pt if present, falling back to my_ai.pt."""
    for name in ("yuki_ai.pt", "my_ai.pt"):
        candidate = base_dir / name
        if candidate.exists():
            return candidate
    return base_dir / "yuki_ai.pt"


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Launch the yuki.ai local web interface.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (default: yuki_ai.pt if present, else my_ai.pt).",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=str(base_dir / "tokenizer" / "tokenizer.json"),
        help="Path to BPE tokenizer JSON.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--open", action="store_true", help="Open browser automatically on startup.")
    return parser.parse_args()


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    args = parse_args()

    # This app is built for private local use. Bind strictly to the loopback
    # interface so it is never reachable from other machines.
    if args.host not in ("127.0.0.1", "localhost"):
        print("[yuki.ai] Local-only app: forcing host binding to 127.0.0.1.")
        args.host = "127.0.0.1"

    ckpt_path = Path(args.checkpoint) if args.checkpoint else resolve_default_checkpoint(base_dir)
    if not ckpt_path.is_absolute():
        ckpt_path = base_dir / ckpt_path
    tok_path = Path(args.tokenizer)
    if not tok_path.is_absolute():
        tok_path = base_dir / tok_path

    device = select_device(args.device)
    print(f"[yuki.ai] Loading {ckpt_path.name} on {device}...")
    app = create_app(ckpt_path, tok_path, device)

    url = f"http://{args.host}:{args.port}"
    print(f"[yuki.ai] Ready at {url}")

    if args.open:
        def _open_browser() -> None:
            time.sleep(1.2)
            webbrowser.open(url)

        threading.Thread(target=_open_browser, daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
