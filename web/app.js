const $ = (id) => document.getElementById(id);
const talk = $("talk");
const talkLabel = $("talkLabel");
const stateEl = $("state");
const chat = $("chat");
const meter = $("meter");
const hint = $("hint");
const metaEl = $("meta");
const banner = $("banner");

const ICONS = {
  LISTENING: "🎤 LISTENING",
  RECORDING: "🗣️ HABLANDO",
  ENDPOINTING: "🗣️ HABLANDO",
  VERIFYING: "🔐 SPEAKER",
  TRANSCRIBING: "📝 TRANSCRIBING",
  THINKING: "🧠 THINKING",
  SYNTHESIZING: "🔊 SPEAKING",
  SPEAKING: "🔊 SPEAKING",
  IDLE: "IDLE",
  ERROR: "ERROR",
};

let ws;
let dummy = true;
let live = false;
let sendingMic = false;
let audioCtx;
let micStream;
let processor;
let playCtx;
let speaking = false;

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => send({ action: "start" });
  ws.onclose = () => setTimeout(connect, 800);
  ws.onmessage = (ev) => onMessage(JSON.parse(ev.data));
}

function send(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(payload));
}

function addBubble(role, text) {
  if (!text) return;
  const div = document.createElement("div");
  div.className = `bubble ${role}`;
  div.innerHTML = `<span class="who">${role === "user" ? "Tú" : "Nova"}</span>${escapeHtml(text)}`;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function onMessage(msg) {
  if (msg.state) stateEl.textContent = ICONS[msg.state] || msg.state;
  if (msg.type === "transcript") {
    addBubble("user", msg.normalized || msg.raw || "");
  }
  if (msg.type === "assistant") {
    addBubble("bot", msg.text || "");
  }
  if (msg.type === "speak_text") {
    maybeSpeak(msg.text || "");
  }
  if (msg.type === "playback") {
    if (!dummy && msg.pcm_b64) playPcm(msg.pcm_b64, msg.sample_rate || 16000);
  }
  if (msg.type === "speaking") {
    speaking = true;
    sendingMic = false;
  }
  if (msg.type === "listening" || msg.state === "LISTENING") {
    speaking = false;
    if (live) sendingMic = true;
  }
  if (msg.type === "metrics") $("metrics").textContent = JSON.stringify(msg, null, 2);
  if (msg.type === "unknown_speaker") addBubble("bot", `UNKNOWN SPEAKER  score=${Number(msg.score).toFixed(3)}`);
}

function pickVoice() {
  const voices = speechSynthesis.getVoices();
  return (
    voices.find((v) => /^es-MX|^es-US|^es-CL|^es-419/i.test(v.lang)) ||
    voices.find((v) => v.lang.toLowerCase().startsWith("es")) ||
    null
  );
}

function maybeSpeak(text) {
  if (!text || !dummy) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "es-MX";
  const v = pickVoice();
  if (v) u.voice = v;
  u.rate = 1.02;
  speechSynthesis.speak(u);
}

async function playPcm(b64, sampleRate) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  const int16 = new Int16Array(bytes.buffer);
  const f32 = new Float32Array(int16.length);
  for (let i = 0; i < int16.length; i += 1) f32[i] = int16[i] / 32768;
  playCtx = playCtx || new AudioContext();
  const buf = playCtx.createBuffer(1, f32.length, sampleRate);
  buf.getChannelData(0).set(f32);
  const src = playCtx.createBufferSource();
  src.buffer = buf;
  src.connect(playCtx.destination);
  sendingMic = false;
  src.start();
}

function resample(input, fromRate, toRate) {
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const n = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    const x = i * ratio;
    const i0 = Math.min(input.length - 1, Math.floor(x));
    const i1 = Math.min(input.length - 1, i0 + 1);
    const frac = x - i0;
    out[i] = input[i0] * (1 - frac) + input[i1] * frac;
  }
  return out;
}

function floatTo16(f32) {
  const out = new Int16Array(f32.length);
  for (let i = 0; i < f32.length; i += 1) {
    const s = Math.max(-1, Math.min(1, f32[i]));
    out[i] = s < 0 ? s * 32768 : s * 32767;
  }
  return out;
}

async function startMic() {
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
  });
  audioCtx = new AudioContext();
  const src = audioCtx.createMediaStreamSource(micStream);
  processor = audioCtx.createScriptProcessor(4096, 1, 1);
  processor.onaudioprocess = (ev) => {
    const input = ev.inputBuffer.getChannelData(0);
    let peak = 0;
    for (let i = 0; i < input.length; i += 1) peak = Math.max(peak, Math.abs(input[i]));
    meter.style.width = `${Math.min(100, peak * 180)}%`;
    if (!live || !sendingMic || speaking) return;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const at16k = resample(input, audioCtx.sampleRate, 16000);
    ws.send(floatTo16(at16k).buffer);
  };
  const silent = audioCtx.createGain();
  silent.gain.value = 0;
  src.connect(processor);
  processor.connect(silent);
  silent.connect(audioCtx.destination);
}

function stopMic() {
  live = false;
  sendingMic = false;
  talk.setAttribute("aria-pressed", "false");
  talkLabel.textContent = "Hablar";
  hint.textContent = "Pulsa Hablar y permite el micrófono.";
  if (processor) processor.disconnect();
  if (audioCtx) audioCtx.close();
  if (micStream) micStream.getTracks().forEach((t) => t.stop());
  processor = null;
  audioCtx = null;
  micStream = null;
  meter.style.width = "0%";
}

talk.onclick = async () => {
  if (live) {
    stopMic();
    return;
  }
  try {
    await startMic();
    live = true;
    sendingMic = true;
    talk.setAttribute("aria-pressed", "true");
    talkLabel.textContent = "Escuchando…";
    hint.textContent = "Habla. Al callar ~0.7 s se cierra el turno y Nova responde en los parlantes de este PC.";
    send({ action: "start" });
  } catch (err) {
    hint.textContent = "No pude usar el micrófono. Permítalo en el navegador o escribe abajo.";
    addBubble("bot", "El navegador no dio acceso al micrófono. Puedes escribir el turno igual.");
  }
};

$("send").onclick = () => {
  const text = $("say").value.trim();
  if (!text) return;
  send({ action: "simulate", text });
  $("say").value = "";
};
$("say").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("send").click();
  }
});
$("clear").onclick = () => {
  send({ action: "clear" });
  chat.innerHTML = "";
};
$("spk").onchange = (e) => send({ action: "speaker", value: e.target.checked });
$("debug").onchange = (e) => send({ action: "debug", value: e.target.checked });
$("profile").onchange = (e) => send({ action: "profile", value: e.target.value });

fetch("/api/status")
  .then((r) => r.json())
  .then((s) => {
    dummy = !!s.dummy;
    metaEl.textContent = `perfil ${s.profile} · ASR ${s.asr || "—"} · LLM ${s.llm || "—"} · TTS ${s.tts || "—"} · audio ${s.audio} · GPU ${s.gpu || "CPU"}`;
    $("profile").value = s.profile || "balanced";
    $("spk").checked = !!s.speaker_enabled;
    if (s.state) stateEl.textContent = ICONS[s.state] || s.state;
    if (dummy) {
      banner.innerHTML =
        "Modo demo en este servidor (sin Whisper/Ollama/Piper). El <strong>micrófono y la voz</strong> son de tu PC. Instala modelos en Windows para calidad real.";
    }
  })
  .catch(() => {});

speechSynthesis.onvoiceschanged = () => pickVoice();
connect();
