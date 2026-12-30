import { ClientWorkerTransport } from "./transport/client.js";
import { ServerTransport } from "./transport/server.js";
import type {
  ChatTurn,
  DemoRuntimeConfig,
  InferenceTransport,
  ModelCapability,
  TransportModel,
} from "./transport/types.js";

const modeServerBtn = document.getElementById("modeServerBtn") as HTMLButtonElement;
const modeClientBtn = document.getElementById("modeClientBtn") as HTMLButtonElement;
const modelSelect = document.getElementById("modelSelect") as HTMLSelectElement;
const presetSelect = document.getElementById("presetSelect") as HTMLSelectElement;
const tempInput = document.getElementById("tempInput") as HTMLInputElement;
const topPInput = document.getElementById("topPInput") as HTMLInputElement;
const maxTokInput = document.getElementById("maxTokInput") as HTMLInputElement;
const tempVal = document.getElementById("tempVal") as HTMLOutputElement;
const topPVal = document.getElementById("topPVal") as HTMLOutputElement;
const maxTokVal = document.getElementById("maxTokVal") as HTMLOutputElement;
const statusText = document.getElementById("statusText") as HTMLSpanElement;
const metricsText = document.getElementById("metricsText") as HTMLSpanElement;
const progressWrap = document.getElementById("progressWrap") as HTMLDivElement;
const progressBar = document.getElementById("progressBar") as HTMLDivElement;
const transcript = document.getElementById("transcript") as HTMLElement;
const promptForm = document.getElementById("promptForm") as HTMLFormElement;
const promptInput = document.getElementById("promptInput") as HTMLTextAreaElement;
const sendBtn = document.getElementById("sendBtn") as HTMLButtonElement;
const stopBtn = document.getElementById("stopBtn") as HTMLButtonElement;
const clearBtn = document.getElementById("clearBtn") as HTMLButtonElement;

let config: DemoRuntimeConfig;
let activeTransport: InferenceTransport;
let serverTransport: ServerTransport | null = null;
let clientTransport: ClientWorkerTransport | null = null;
let availableModels: TransportModel[] = [];
let history: ChatTurn[] = [];
let activeAbort: AbortController | null = null;

function selectedModel(): TransportModel | undefined {
  return availableModels.find((m) => m.id === modelSelect.value);
}

function activeCapability(): ModelCapability {
  const m = selectedModel();
  if (!m) return "chat";
  return m.capabilities.includes("chat") ? "chat" : "completions";
}

function renderTurn(role: "user" | "assistant", text: string): HTMLDivElement {
  const div = document.createElement("div");
  div.className = `turn ${role}`;
  const label = document.createElement("span");
  label.className = "turn-role";
  label.textContent = role;
  const body = document.createElement("span");
  body.className = "turn-body";
  body.textContent = text;
  div.append(label, body);
  transcript.append(div);
  transcript.scrollTop = transcript.scrollHeight;
  return div;
}

async function refreshModels() {
  modelSelect.innerHTML = "";
  statusText.textContent = `Loading models (${activeTransport.kind})...`;
  try {
    availableModels = await activeTransport.listModels();
    if (availableModels.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent =
        activeTransport.kind === "client"
          ? "No browser models configured in public/config.json"
          : "No models returned by server";
      modelSelect.append(opt);
      sendBtn.disabled = true;
      statusText.textContent = "No models available";
      return;
    }
    for (const m of availableModels) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.label ?? m.id} (${m.capabilities.join("/")})`;
      modelSelect.append(opt);
    }
    sendBtn.disabled = false;
    statusText.textContent = `Ready (${activeTransport.kind} · ${activeCapability()})`;
  } catch (err) {
    sendBtn.disabled = true;
    statusText.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
}

async function switchMode(mode: "server" | "client") {
  modeServerBtn.classList.toggle("active", mode === "server");
  modeClientBtn.classList.toggle("active", mode === "client");
  activeTransport = mode === "server" && serverTransport ? serverTransport : clientTransport!;
  progressWrap.hidden = true;
  await refreshModels();
}

async function init() {
  tempInput.addEventListener("input", () => (tempVal.textContent = Number(tempInput.value).toFixed(2)));
  topPInput.addEventListener("input", () => (topPVal.textContent = Number(topPInput.value).toFixed(2)));
  maxTokInput.addEventListener("input", () => (maxTokVal.textContent = maxTokInput.value));

  const res = await fetch("/config.json");
  config = (await res.json()) as DemoRuntimeConfig;

  if (config.server.enabled) {
    serverTransport = new ServerTransport(config.server.baseUrl);
  } else {
    modeServerBtn.disabled = true;
  }
  if (config.client.enabled) {
    clientTransport = new ClientWorkerTransport(config.client.models, config.client.transformersCdn);
  } else {
    modeClientBtn.disabled = true;
  }

  const defaultOpt = document.createElement("option");
  defaultOpt.value = "";
  defaultOpt.textContent = "Choose a preset...";
  presetSelect.append(defaultOpt);
  config.presets.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.label;
    presetSelect.append(opt);
  });
  presetSelect.addEventListener("change", () => {
    const idx = Number(presetSelect.value);
    const preset = config.presets[idx];
    if (preset) promptInput.value = preset.prompt;
  });

  modeServerBtn.addEventListener("click", () => void switchMode("server"));
  modeClientBtn.addEventListener("click", () => void switchMode("client"));
  modelSelect.addEventListener("change", () => {
    statusText.textContent = `Ready (${activeTransport.kind} · ${activeCapability()})`;
  });

  clearBtn.addEventListener("click", () => {
    history = [];
    transcript.innerHTML = "";
    metricsText.textContent = "";
  });

  stopBtn.addEventListener("click", () => {
    activeAbort?.abort();
  });

  promptForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = promptInput.value.trim();
    const model = selectedModel();
    if (!text || !model) return;

    const mode = activeCapability();
    promptInput.value = "";
    renderTurn("user", text);
    if (mode === "chat") {
      history.push({ role: "user", content: text });
    }

    const assistantEl = renderTurn("assistant", "");
    const bodySpan = assistantEl.querySelector(".turn-body") as HTMLSpanElement;

    activeAbort = new AbortController();
    sendBtn.disabled = true;
    stopBtn.disabled = false;
    statusText.textContent = "Generating...";
    metricsText.textContent = "";

    const t0 = performance.now();
    let ttftMs: number | null = null;
    let chunks = 0;
    let fullReply = "";

    try {
      for await (const evt of activeTransport.stream(
        {
          model: model.id,
          mode,
          messages: mode === "chat" ? history : undefined,
          prompt: mode === "completions" ? text : undefined,
          temperature: Number(tempInput.value),
          topP: Number(topPInput.value),
          maxTokens: Number(maxTokInput.value),
        },
        activeAbort.signal,
      )) {
        if (evt.type === "status" && evt.status) {
          statusText.textContent = evt.status;
        } else if (evt.type === "progress" && typeof evt.progress === "number") {
          progressWrap.hidden = false;
          progressBar.style.width = `${evt.progress.toFixed(1)}%`;
          if (evt.status) statusText.textContent = evt.status;
        } else if (evt.type === "delta" && evt.text) {
          progressWrap.hidden = true;
          if (ttftMs === null) ttftMs = performance.now() - t0;
          chunks += 1;
          fullReply += evt.text;
          bodySpan.textContent = fullReply;
          transcript.scrollTop = transcript.scrollHeight;
          const elapsedS = Math.max((performance.now() - t0) / 1000, 0.001);
          metricsText.textContent = `TTFT ${Math.round(ttftMs)}ms · ${(chunks / elapsedS).toFixed(1)} chunks/s`;
        }
      }

      if (mode === "chat" && fullReply) {
        history.push({ role: "assistant", content: fullReply });
      }
      statusText.textContent = `Done (${activeTransport.kind} · ${mode})`;
    } catch (err) {
      if (activeAbort.signal.aborted) {
        statusText.textContent = "Stopped";
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        bodySpan.textContent = `[Error] ${msg}`;
        statusText.textContent = "Error";
      }
    } finally {
      activeAbort = null;
      sendBtn.disabled = false;
      stopBtn.disabled = true;
    }
  });

  await switchMode(config.defaultMode);
}

void init();
