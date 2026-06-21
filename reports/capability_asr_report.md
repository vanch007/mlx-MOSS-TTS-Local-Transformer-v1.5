# MOSS-TTS Capability ASR Report

- Warmup: `pass`; model load/cold-start generation is excluded from case RTF.

| capability | case | audio | status | CER | similarity | gen RTF | ASR RTF | expected | ASR text |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| direct TTS | direct_chinese | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/direct_chinese.wav) | pass | 0.0 | 1.0 | 0.6954 | 1.4783 | 你好，这是本地语音测试。 | 你好，这是本地语音测试。 |
| English synthesis | direct_english | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/direct_english.wav) | pass | 0.0 | 1.0 | 0.7249 | 1.9771 | This is a local speech test. | This is a local speech test. |
| multilingual code-switching | code_switch | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/code_switch.wav) | pass | 0.0667 | 0.9333 | 0.7392 | 2.0341 | 你好 MOSS local test. | 你好，most local test。 |
| pause markup passthrough | pause_markup | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/pause_markup.wav) | pass | 0.0 | 1.0 | 0.7335 | 1.2 | 你好。请稍等。继续测试。 | 你好，请稍等，继续测试。 |
| duration/token control | duration_tokens | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/duration_tokens.wav) | pass | 0.0 | 1.0 | 0.7988 | 3.7694 | 短句测试。 | 短句测试。 |
| instruction/quality fields | style_fields | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/style_fields.wav) | pass | 0.0 | 1.0 | 0.7052 | 1.3824 | 请平静地说这一句。 | 请平静地说这一句。 |
| sound_event/ambient_sound fields | sound_ambient_fields | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/sound_ambient_fields.wav) | pass | 0.0 | 1.0 | 0.7943 | 2.838 | 环境字段测试。 | 环境字段测试。 |
| zero-shot voice cloning path | voice_clone_reference | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/voice_clone_reference.wav) | pass | 0.0 | 1.0 | 0.8361 | 2.7045 | 参考声音测试。 | 参考声音测试。 |
| continuation mode | continuation_reference | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/continuation_reference.wav) | pass | 0.0 | 1.0 | 0.836 | 2.7023 | 继续说下一句。 | 继续说下一句。 |
| streaming generation | streaming_generation | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/streaming_generation.wav) | pass | 0.0 | 1.0 | 1.1777 | 2.3742 | 流式生成测试。 | 流式生成测试。 |
| OpenAI/SGLang-compatible aliases | official_aliases | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/official_aliases.wav) | pass | 0.0 | 1.0 | 0.8541 | 2.5247 | 别名接口测试。 | 别名接口测试。 |
| sampling controls passthrough | sampling_controls | [wav](/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/sampling_controls.wav) | pass | 0.0 | 1.0 | 0.7905 | 2.3997 | 采样参数测试。 | 采样参数测试。 |

## Audio Preview

### direct_chinese (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/direct_chinese.wav"></audio>

- Expected: `你好，这是本地语音测试。`
- ASR: `你好，这是本地语音测试。`

### direct_english (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/direct_english.wav"></audio>

- Expected: `This is a local speech test.`
- ASR: `This is a local speech test.`

### code_switch (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/code_switch.wav"></audio>

- Expected: `你好 MOSS local test.`
- ASR: `你好，most local test。`

### pause_markup (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/pause_markup.wav"></audio>

- Expected: `你好。请稍等。继续测试。`
- ASR: `你好，请稍等，继续测试。`

### duration_tokens (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/duration_tokens.wav"></audio>

- Expected: `短句测试。`
- ASR: `短句测试。`

### style_fields (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/style_fields.wav"></audio>

- Expected: `请平静地说这一句。`
- ASR: `请平静地说这一句。`

### sound_ambient_fields (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/sound_ambient_fields.wav"></audio>

- Expected: `环境字段测试。`
- ASR: `环境字段测试。`

### voice_clone_reference (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/voice_clone_reference.wav"></audio>

- Expected: `参考声音测试。`
- ASR: `参考声音测试。`

### continuation_reference (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/continuation_reference.wav"></audio>

- Expected: `继续说下一句。`
- ASR: `继续说下一句。`

### streaming_generation (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/streaming_generation.wav"></audio>

- Expected: `流式生成测试。`
- ASR: `流式生成测试。`

### official_aliases (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/official_aliases.wav"></audio>

- Expected: `别名接口测试。`
- ASR: `别名接口测试。`

### sampling_controls (pass)

<audio controls src="/Users/vanch/mlx-MOSS-TTS-Local-Transformer-v1.5/outputs/capability_asr/audio/sampling_controls.wav"></audio>

- Expected: `采样参数测试。`
- ASR: `采样参数测试。`

