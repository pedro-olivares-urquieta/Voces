const ws = new WebSocket(`ws://${location.host}/ws`);
const $ = (id) => document.getElementById(id);
const stateEl = $("state");
const userEl = $("user");
const asstEl = $("assistant");
const metricsEl = $("metrics");
const metaEl = $("meta");
let muted = false;

const ICONS = {
  LISTENING: "🎤 LISTENING",
  RECORDING: "🗣️ SPEECH DETECTED",
  ENDPOINTING: "🗣️ SPEECH DETECTED",
  VERIFYING: "🔐 SPEAKER",
  TRANSCRIBING: "📝 TRANSCRIBING",
  THINKING: "🧠 THINKING",
  SYNTHESIZING: "🔊 SPEAKING",
  SPEAKING: "🔊 SPEAKING",
  IDLE: "IDLE",
  ERROR: "ERROR",
  INTERRUPTED: "INTERRUPTED",
};

function send(payload) {
  if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(payload));
}

ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.state) {
    const label = ICONS[msg.state] || msg.state;
    if (msg.type === "speaker") {
      stateEl.textContent = `🔐 SPEAKER ${Number(msg.score).toFixed(2)}`;
    } else {
      stateEl.textContent = label;
    }
  }
  if (msg.type === "transcript") {
    userEl.textContent = `RAW: ${msg.raw || ""}\nNORMALIZED: ${msg.normalized || ""}`;
  }
  if (msg.type === "assistant") asstEl.textContent = msg.text || "";
  if (msg.type === "metrics") {
    metricsEl.textContent = JSON.stringify(msg, null, 2);
  }
  if (msg.type === "unknown_speaker") {
    asstEl.textContent = `UNKNOWN SPEAKER  score=${Number(msg.score).toFixed(3)}`;
  }
};

$("start").onclick = () => send({ action: "start" });
$("stop").onclick = () => send({ action: "stop" });
$("mute").onclick = () => {
  muted = !muted;
  send({ action: "mute", value: muted });
  $("mute").textContent = muted ? "Unmute" : "Mute";
};
$("clear").onclick = () => {
  send({ action: "clear" });
  userEl.textContent = "";
  asstEl.textContent = "";
};
$("spk").onchange = (e) => send({ action: "speaker", value: e.target.checked });
$("debug").onchange = (e) => send({ action: "debug", value: e.target.checked });
$("profile").onchange = (e) => send({ action: "profile", value: e.target.value });
$("mic").onchange = (e) => send({ action: "mic", value: e.target.value || "auto" });
$("spkdev").onchange = (e) => send({ action: "speaker_device", value: e.target.value || "auto" });
$("enroll").onclick = (e) => {
  e.preventDefault();
  alert("En una terminal local: python -m assistant.enroll\nLuego: python -m assistant.calibrate_speaker");
};

function simulateTurn() {
  const text = $("say").value.trim();
  if (!text) return;
  send({ action: "simulate", text });
}

$("send").onclick = simulateTurn;
$("say").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    simulateTurn();
  }
});

fetch("/api/status")
  .then((r) => r.json())
  .then((s) => {
    metaEl.textContent =
      `perfil ${s.profile} · ASR ${s.asr || "—"} · LLM ${s.llm || "—"} · TTS ${s.tts || "—"} · GPU ${s.gpu || "CPU"} · VRAM ${s.vram_gb ?? "—"}`;
    $("profile").value = s.profile || "balanced";
    $("spk").checked = !!s.speaker_enabled;
    $("debug").checked = !!s.debug;
    if (s.state) stateEl.textContent = ICONS[s.state] || s.state;
  })
  .catch(() => {});
