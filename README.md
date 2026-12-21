# mlx-MOSS-TTS-Local-Transformer-v1.5

Local Apple Silicon MLX project for `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5`.

The project keeps the original model contract intact: direct TTS, continuation-style prompts through conversations, zero-shot voice cloning, language tags, duration/token control, explicit pause markup such as `[pause 3.2s]`, quality/instruction fields, multilingual synthesis, code-switching, and streaming-capable generation through the underlying MLX runtime.

## Status

- `pass`: local project scaffold, CLI, API, WebUI, request schema, and conversion audit tools are present.
- `pass`: full MOSS-TTS-Local-Transformer-v1.5 checkpoint is downloaded and audited in `models/MOSS-TTS-Local-Transformer-v1.5`.
- `pass`: MOSS-Audio-Tokenizer-v2 is cached locally and end-to-end CLI/API smoke generation has produced 48 kHz stereo WAV files.
- `pending`: numeric parity against PyTorch official remote-code inference.

## Model Capabilities And Languages

This project targets `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5` and keeps
the user-facing contract aligned with the upstream `MOSS-TTS-v1.5` family where
the MLX runtime supports it.

Core capabilities:

- Direct text-to-speech without a reference speaker.
- Zero-shot voice cloning from `ref_audio` with optional `ref_text`.
- Long-form speech generation.
- Multilingual synthesis with recommended `language` tags.
- Code-switching inside one prompt.
- Token-level duration control through `tokens`, `token_count`, or `duration_tokens`.
- Pinyin and IPA pronunciation control when provided directly in text.
- Explicit pause control with inline markers such as `[pause 3.2s]`.
- Punctuation-following prosody for long text.
- Reference-based continuation; this wrapper defaults to a content-safe continuation path for local MLX generation.
- Streaming-capable local generation through the MLX runtime.
- Style and prompt fields: `instruction`, `quality`, `sound_event`, and `ambient_sound`.

MOSS-TTS-v1.5 supports 31 languages:

| Language | Code | Language | Code | Language | Code |
|---|---:|---|---:|---|---:|
| Chinese | `zh` | Cantonese | `yue` | English | `en` |
| Arabic | `ar` | Czech | `cs` | Danish | `da` |
| Dutch | `nl` | Finnish | `fi` | French | `fr` |
| German | `de` | Greek | `el` | Hebrew | `he` |
| Hindi | `hi` | Hungarian | `hu` | Italian | `it` |
| Japanese | `ja` | Korean | `ko` | Macedonian | `mk` |
| Malay | `ms` | Persian / Farsi | `fa` | Polish | `pl` |
| Portuguese | `pt` | Romanian | `ro` | Russian | `ru` |
| Spanish | `es` | Swahili | `sw` | Swedish | `sv` |
| Tagalog | `tl` | Thai | `th` | Turkish | `tr` |
| Vietnamese | `vi` |  |  |  |  |

Use the language name accepted by the runtime when calling this local wrapper,
for example `Chinese`, `English`, `French`, or `Vietnamese`. For languages other
than Chinese and English, setting `language` is strongly recommended.

## Install

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

For local development against your existing `mlx-audio` checkout:

```bash
python -m pip install -e /Users/vanch/mlx-audio
python -m pip install -e .
```

## Convert / Download

Audit the Hugging Face model without downloading weights:

```bash
python -m mlx_moss_tts_local.convert \
  --output-dir models/MOSS-TTS-Local-Transformer-v1.5 \
  --skip-weights
```

Download the full model snapshot:

```bash
bash scripts/download_full_model.sh
```

The converter preserves original files. MOSS v1.5 safetensors are already in an MLX-loadable layout for the supported `mlx_audio` runtime, so conversion is primarily snapshot materialization plus compatibility auditing rather than destructive key rewriting.

If Hugging Face tooling fails with an `Invalid port ':1'` error on this Mac, run the provided script; it clears the problematic local proxy variables only for the download command.

## Generate

```bash
python -m mlx_moss_tts_local.cli \
  --model models/MOSS-TTS-Local-Transformer-v1.5 \
  --text "Hello, this is MOSS TTS Local Transformer running on MLX." \
  --language English \
  --output outputs/hello.wav
```

Voice cloning:

```bash
python -m mlx_moss_tts_local.cli \
  --model models/MOSS-TTS-Local-Transformer-v1.5 \
  --text "This is a cloned voice sample." \
  --language English \
  --ref-audio /absolute/path/to/reference.wav \
  --output outputs/clone.wav
```

Important generation parameters are exposed and passed through:

- `--max-tokens`
- `--text-temperature`, `--text-top-p`, `--text-top-k`
- `--audio-temperature`, `--audio-top-p`, `--audio-top-k`
- `--audio-repetition-penalty`
- `--stream`, `--streaming-interval`
- `--instruction`, `--tokens`, `--quality`, `--sound-event`, `--ambient-sound`
- `--ref-text`, `--mode generation|continuation`
- `--extra-json '{"any_mlx_audio_generate_kwarg": "..."}'`

The JSON API accepts the same known fields and also allows extra JSON keys,
which are passed through to the underlying `mlx_audio` MOSS `generate(...)`
runtime. This keeps the wrapper from narrowing upstream options.

For content fidelity, `[pause Ns]` markup and multi-sentence generation are
split into short generation units and stitched back together with real silence.
`mode="continuation"` defaults to a content-safe reference generation path; pass
`{"native_continuation": true}` or `{"strict_continuation": true}` to use the
upstream native continuation path directly.

Compatibility aliases are normalized for SGLang/OpenAI-style clients:

- `input` -> `text`
- `instructions` -> `instruction`
- `token_count` / `duration_tokens` -> `tokens`
- `references[].audio_path` / `references[].text` -> `ref_audio` / `ref_text`
- `response_format` maps to `format` for supported file formats.

## API And WebUI

```bash
bash scripts/run_server.sh
```

Open:

- WebUI: `http://127.0.0.1:7860/`
- Health: `http://127.0.0.1:7860/health`
- JSON API: `POST /v1/audio/speech`
- OpenAI-compatible alias: `POST /audio/speech`

Example:

```bash
curl -X POST http://127.0.0.1:7860/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"text":"Bonjour, ceci est un test local.","language":"French"}' \
  --output outputs/api.wav
```

## Evidence

Sources checked on 2026-06-21:

- Hugging Face model card/API for `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5`
- Hugging Face model card for `OpenMOSS-Team/MOSS-TTS-v1.5`, checked on 2026-06-22
- `OpenMOSS/MOSS-TTS` README/news and feature docs
- LMSYS SGLang-Omni architecture writeup for MOSS-TTS Local Transformer v1.5
- Local `/Users/vanch/mlx-audio` MOSS runtime files

Known architecture facts:

- Model type: `moss_tts_local`
- Backbone: Qwen3-4B
- Audio representation: `[T, 13]`, one text/control channel plus 12 RVQ codebook channels
- Codec: MOSS-Audio-Tokenizer-v2, 48 kHz stereo
- Generation path: preprocessing/reference encoding, global transformer plus local transformer sampling, codec decoding

Local smoke evidence:

- CLI: `outputs/smoke_zh.wav`, 48 kHz stereo, 0.64 seconds, `max_tokens=8`.
- API: `outputs/api_final_smoke_zh.wav`, 48 kHz stereo, 0.08 seconds, `max_tokens=1`.
- Voice cloning path: `outputs/clone_ref_smoke_zh.wav`, using `outputs/smoke_zh.wav` as `ref_audio` with `ref_text`.
- Streaming path: `outputs/api_stream_smoke_zh.wav`, 48 kHz stereo, streamed generation with empty final chunk handling in the wrapper.
- Alignment matrix: `reports/alignment_report.json`, covering official aliases, reference input, style/duration fields, sampling aliases, continuation, and streaming controls.
- Capability ASR matrix: `reports/capability_asr_report.json` and `reports/capability_asr_report.md`, covering 12 capabilities with local Qwen3-ASR content checks plus generation/ASR RTF. The Markdown report includes per-case WAV links and audio controls. Current result is `pass`: 12/12 pass. A warmup generation is run first so model-load cold start is excluded from per-case RTF.
- Peak memory during smoke generation: about 17 GB.

Run the alignment matrix:

```bash
python scripts/run_alignment_tests.py \
  --api-url http://127.0.0.1:7860/v1/audio/speech
```

Run the capability ASR matrix:

```bash
PYTHONPATH=src /Users/vanch/mlx-audio/.venv/bin/python \
  scripts/run_capability_asr_tests.py
```

## Author

- **X (Twitter)**: [@vanchYe](https://x.com/vanchYe) — Mac Local AI / Apple Silicon MLX benchmarks & ports
- **GitHub**: [vanch007](https://github.com/vanch007)
