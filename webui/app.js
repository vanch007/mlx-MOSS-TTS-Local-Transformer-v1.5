const fields = [
  "text",
  "language",
  "mode",
  "ref_audio",
  "ref_text",
  "instruction",
  "quality",
  "sound_event",
  "ambient_sound",
];

const numberFields = [
  "max_tokens",
  "tokens",
  "text_temperature",
  "text_top_p",
  "text_top_k",
  "audio_temperature",
  "audio_top_p",
  "audio_top_k",
  "audio_repetition_penalty",
  "streaming_interval",
];

const booleanFields = [
  "do_sample",
  "stream",
];

const button = document.getElementById("generate");
const statusEl = document.getElementById("status");
const audioEl = document.getElementById("audio");
const metaEl = document.getElementById("meta");

function payload() {
  const data = { format: "wav" };
  for (const id of fields) {
    const value = document.getElementById(id).value.trim();
    if (value) data[id] = value;
  }
  for (const id of numberFields) {
    const value = document.getElementById(id).value;
    if (value !== "") data[id] = Number(value);
  }
  for (const id of booleanFields) {
    data[id] = document.getElementById(id).checked;
  }
  return data;
}

button.addEventListener("click", async () => {
  button.disabled = true;
  statusEl.textContent = "generating";
  metaEl.textContent = "{}";
  try {
    const res = await fetch("/v1/audio/speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload()),
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(text);
    }
    const meta = res.headers.get("X-MOSS-TTS-Meta");
    const blob = await res.blob();
    audioEl.src = URL.createObjectURL(blob);
    metaEl.textContent = meta ? JSON.stringify(JSON.parse(meta), null, 2) : "{}";
    statusEl.textContent = "ready";
  } catch (error) {
    statusEl.textContent = "error";
    metaEl.textContent = String(error);
  } finally {
    button.disabled = false;
  }
});
