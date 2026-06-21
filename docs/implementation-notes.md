# Implementation Notes

## Contract

This project keeps the upstream MOSS-TTS Local Transformer v1.5 contract rather than inventing a new prompt format.

Supported request fields:

- `text`
- `language`
- `ref_audio`
- `ref_text`
- `mode`
- `instruction`
- `tokens`
- `quality`
- `sound_event`
- `ambient_sound`
- sampling controls for text and audio channels
- streaming controls

Compatibility aliases:

- `input` -> `text`
- `instructions` -> `instruction`
- `token_count` / `duration_tokens` -> `tokens`
- `references[].audio_path` / `references[].text` -> `ref_audio` / `ref_text`

## Runtime Boundary

The current runtime uses `mlx_audio` as the MLX implementation for:

- MOSS v1.5 config parsing
- Qwen3 backbone
- 12-codebook local transformer sampling
- MOSS-Audio-Tokenizer-v2 encode/decode

This avoids mutating `/Users/vanch/mlx-audio`, which currently has unrelated local changes, and gives this project its own stable CLI/API/WebUI surface.

## Content Fidelity Guards

- `[pause Ns]` markup is split into separate text generations with inserted silence instead of being sent directly to the model.
- Multi-sentence generation is split into sentence-level units before stitching to avoid early stop after the first sentence.
- `mode="continuation"` uses a content-safe reference generation path by default. Use extra JSON `{"native_continuation": true}` or `{"strict_continuation": true}` to force the upstream native continuation implementation.
- Capability ASR cases use content-first token budgets; duration-control remains explicitly tested with `tokens` + `max_tokens`.

## Evidence Status

- Model metadata and source files: `pass` after `convert --skip-weights`.
- Full weights present: `pass`; `model.safetensors` is present locally.
- Audio generation: `pass`; CLI, API, voice clone, continuation, and streaming matrix generated 48 kHz stereo WAVs.
- Alignment report: `pass` at `reports/alignment_report.json`.
- Capability ASR report: `pass` at `reports/capability_asr_report.json`; 12/12 capability cases pass local ASR content threshold. The report uses a warmup generation before measured cases and embeds per-case audio preview controls in `reports/capability_asr_report.md`.
- PyTorch parity: `pending`; requires official remote-code inference comparison.
