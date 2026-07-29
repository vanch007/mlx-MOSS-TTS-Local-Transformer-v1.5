from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .constants import DEFAULT_MODEL_ID, DEFAULT_OUTPUT_DIR
from .env import sanitize_proxy_env_for_hf
from .schema import TTSRequest, TTSResponse

PAUSE_MARKUP_RE = re.compile(r"\[pause\s+([0-9]+(?:\.[0-9]+)?)s\]", re.IGNORECASE)
SENTENCE_RE = re.compile(r"[^。！？!?.]+[。！？!?.]?")


def _audio_tokenizer_candidates(model_path: Path) -> list[Path]:
    """Return local MOSS codec locations without initiating a Hub download."""
    candidates: list[Path] = []
    configured = os.environ.get("MOSS_AUDIO_TOKENIZER_PATH", "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.append(model_path / "audio_tokenizer")

    hub_root = Path(
        os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub")
    ).expanduser()
    cache_dir = hub_root / "models--OpenMOSS-Team--MOSS-Audio-Tokenizer-v2"
    ref = cache_dir / "refs" / "main"
    if ref.exists():
        snapshot = cache_dir / "snapshots" / ref.read_text(encoding="utf-8").strip()
        candidates.append(snapshot)
    candidates.extend((cache_dir / "snapshots").glob("*"))
    return candidates


def _missing_audio_tokenizer_shards(path: Path) -> list[str]:
    """Return declared MOSS codec shards that are absent from a local snapshot."""
    index_path = path / "model.safetensors.index.json"
    if not index_path.exists():
        return [] if (path / "model.safetensors").exists() else ["model.safetensors"]
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        shards = sorted(set(payload.get("weight_map", {}).values()))
    except (OSError, json.JSONDecodeError, AttributeError):
        return ["valid model.safetensors.index.json"]
    return [shard for shard in shards if not (path / shard).exists()]


def resolve_local_audio_tokenizer(model_path: str | Path) -> Path:
    """Locate a complete MOSS codec snapshot, failing before any network access."""
    checked: list[Path] = []
    incomplete: list[tuple[Path, list[str]]] = []
    for candidate in _audio_tokenizer_candidates(Path(model_path)):
        candidate = candidate.expanduser()
        if candidate in checked or not candidate.exists():
            continue
        checked.append(candidate)
        if not (candidate / "config.json").exists():
            continue
        missing = _missing_audio_tokenizer_shards(candidate)
        if not missing:
            return candidate.resolve()
        incomplete.append((candidate, missing))

    details = "; ".join(
        f"{path} missing {', '.join(missing)}" for path, missing in incomplete
    ) or "no local codec snapshot was found"
    raise FileNotFoundError(
        "A complete local MOSS-Audio-Tokenizer-v2 snapshot is required; "
        "automatic download is disabled. "
        f"Checked: {details}. Set MOSS_AUDIO_TOKENIZER_PATH to a complete snapshot."
    )


def _to_numpy(audio: Any) -> np.ndarray:
    if isinstance(audio, np.ndarray):
        return audio
    import mlx.core as mx

    if isinstance(audio, mx.array):
        return np.array(audio.tolist())
    if hasattr(audio, "__array__"):
        return np.asarray(audio)
    return np.array(audio)


def _audio_duration_text(samples: int, sample_rate: int) -> str:
    total_seconds = float(samples) / float(sample_rate)
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"


def _concat_audio_chunks(chunks: list[Any]) -> np.ndarray:
    arrays: list[np.ndarray] = []
    target_channels: int | None = None
    for chunk in chunks:
        audio = _to_numpy(chunk.audio)
        if audio.size == 0:
            continue
        if audio.ndim == 2:
            target_channels = audio.shape[1]
        arrays.append(audio)

    if not arrays:
        return np.zeros((0,), dtype=np.float32)

    if target_channels is not None:
        normalized = []
        for audio in arrays:
            if audio.ndim == 1:
                audio = audio[:, None]
            if audio.shape[1] == 1 and target_channels > 1:
                audio = np.repeat(audio, target_channels, axis=1)
            normalized.append(audio)
        arrays = normalized

    return np.concatenate(arrays, axis=0)


def _concat_audio_arrays(arrays: list[np.ndarray]) -> np.ndarray:
    if not arrays:
        return np.zeros((0,), dtype=np.float32)

    target_channels = next(
        (audio.shape[1] for audio in arrays if audio.ndim == 2), None
    )
    if target_channels is None:
        return np.concatenate(arrays, axis=0)

    normalized = []
    for audio in arrays:
        if audio.ndim == 1:
            audio = audio[:, None]
        if audio.shape[1] == 1 and target_channels > 1:
            audio = np.repeat(audio, target_channels, axis=1)
        normalized.append(audio)
    return np.concatenate(normalized, axis=0)


def _split_sentences(text: str) -> list[str]:
    parts = [match.group(0) for match in SENTENCE_RE.finditer(text)]
    parts = [part for part in parts if part.strip()]
    return parts or [text]


def _split_text_units(text: str) -> list[str | float]:
    parts: list[str | float] = []
    pos = 0
    for match in PAUSE_MARKUP_RE.finditer(text):
        chunk = text[pos : match.start()]
        if chunk.strip():
            parts.extend(_split_sentences(chunk))
        parts.append(float(match.group(1)))
        pos = match.end()
    tail = text[pos:]
    if tail.strip():
        parts.extend(_split_sentences(tail))
    return parts


def _needs_segmented_generation(text: str) -> bool:
    parts = _split_text_units(text)
    text_parts = [part for part in parts if isinstance(part, str)]
    return len(parts) > 1 or len(text_parts) > 1


@dataclass
class RuntimeGenerationResult:
    audio: np.ndarray
    sample_rate: int
    samples: int
    token_count: int | None
    audio_duration: str
    real_time_factor: float
    processing_time_seconds: float
    peak_memory_usage: float | None = None


@dataclass
class TTSRuntime:
    model_ref: str = DEFAULT_MODEL_ID
    lazy: bool = True
    strict: bool = True
    _model: Any | None = None

    def load(self):
        if self._model is None:
            sanitize_proxy_env_for_hf()
            from mlx_audio.tts import load

            audio_tokenizer_path = resolve_local_audio_tokenizer(self.model_ref)
            self._model = load(self.model_ref, lazy=self.lazy, strict=self.strict)
            # The upstream config stores a Hub repo ID.  Pass the verified local
            # snapshot through instead so first synthesis cannot silently start
            # a multi-gigabyte codec download.
            self._model.config.audio_tokenizer_pretrained_name_or_path = str(
                audio_tokenizer_path
            )
        return self._model

    def generate(self, request: TTSRequest) -> tuple[Any, TTSResponse]:
        model_ref = request.model or self.model_ref
        if model_ref != self.model_ref:
            runtime = TTSRuntime(model_ref=model_ref, lazy=self.lazy, strict=self.strict)
            return runtime.generate(request)

        if (
            request.mode == "generation"
            and not request.stream
            and _needs_segmented_generation(request.text)
        ):
            return self._generate_segmented_text(request)

        if request.seed is not None:
            import mlx.core as mx

            mx.random.seed(int(request.seed))

        model = self.load()
        started = time.perf_counter()
        extra_kwargs = request.passthrough_extra()
        native_continuation = bool(
            extra_kwargs.pop("native_continuation", False)
            or extra_kwargs.pop("strict_continuation", False)
        )
        mode = request.mode
        if request.mode == "continuation" and not native_continuation:
            mode = "generation"

        generation_kwargs = {
            "text": request.text,
            "language": request.language,
            "ref_audio": request.ref_audio,
            "ref_text": request.ref_text,
            "mode": mode,
            "instruction": request.instruction,
            "tokens": request.tokens,
            "quality": request.quality,
            "sound_event": request.sound_event,
            "ambient_sound": request.ambient_sound,
            "max_tokens": request.max_tokens,
            "do_sample": request.do_sample,
            "text_temperature": request.text_temperature,
            "text_top_p": request.text_top_p,
            "text_top_k": request.text_top_k,
            "audio_temperature": request.audio_temperature,
            "audio_top_p": request.audio_top_p,
            "audio_top_k": request.audio_top_k,
            "audio_repetition_penalty": request.audio_repetition_penalty,
            "stream": request.stream,
            "streaming_interval": request.streaming_interval,
        }
        generation_kwargs = {
            key: value for key, value in generation_kwargs.items() if value is not None
        }
        generation_kwargs.update(extra_kwargs)

        chunks = list(model.generate(**generation_kwargs))
        if not chunks:
            raise RuntimeError("MOSS-TTS returned no audio chunks")

        final = chunks[-1]
        if request.stream and len(chunks) > 1:
            audio = _concat_audio_chunks(chunks)
            final.audio = audio
            final.samples = int(audio.shape[0])
            final.token_count = int(
                sum(int(getattr(chunk, "token_count", 0) or 0) for chunk in chunks)
            )
            final.audio_duration = _audio_duration_text(
                final.samples, int(final.sample_rate)
            )
            elapsed = time.perf_counter() - started
            final.processing_time_seconds = elapsed
            duration = final.samples / float(final.sample_rate)
            final.real_time_factor = elapsed / duration if duration else 0.0

        response = TTSResponse(
            output="",
            model=model_ref,
            sample_rate=int(final.sample_rate),
            samples=int(getattr(final, "samples", len(_to_numpy(final.audio)))),
            token_count=getattr(final, "token_count", None),
            audio_duration=getattr(final, "audio_duration", None),
            real_time_factor=getattr(final, "real_time_factor", None),
            processing_time_seconds=getattr(
                final, "processing_time_seconds", time.perf_counter() - started
            ),
            peak_memory_usage=getattr(final, "peak_memory_usage", None),
        )
        return final, response

    def _generate_segmented_text(
        self, request: TTSRequest
    ) -> tuple[RuntimeGenerationResult, TTSResponse]:
        started = time.perf_counter()
        parts = _split_text_units(request.text)
        audio_parts: list[np.ndarray] = []
        pending_pauses: list[float] = []
        sample_rate: int | None = None
        channels: int | None = None
        dtype = np.float32
        token_count = 0
        peak_memory_usage: float | None = None

        def append_pending_pauses() -> None:
            nonlocal pending_pauses
            if sample_rate is None:
                return
            for pause_seconds in pending_pauses:
                samples = max(0, int(round(pause_seconds * sample_rate)))
                if samples == 0:
                    continue
                shape = (samples, channels) if channels and channels > 1 else (samples,)
                audio_parts.append(np.zeros(shape, dtype=dtype))
            pending_pauses = []

        for part in parts:
            if isinstance(part, float):
                pending_pauses.append(part)
                continue

            segment_request = request.model_copy(
                update={
                    "text": part,
                    "stream": False,
                }
            )
            result, response = self.generate(segment_request)
            audio = _to_numpy(result.audio)
            if audio.size == 0:
                continue

            sample_rate = int(result.sample_rate)
            dtype = audio.dtype
            if audio.ndim == 2:
                channels = int(audio.shape[1])
            elif channels is None:
                channels = 1
            append_pending_pauses()
            audio_parts.append(audio)
            if response.token_count is not None:
                token_count += int(response.token_count)
            if response.peak_memory_usage is not None:
                peak_memory_usage = max(
                    peak_memory_usage or 0.0, float(response.peak_memory_usage)
                )

        append_pending_pauses()
        audio = _concat_audio_arrays(audio_parts)
        if sample_rate is None:
            raise RuntimeError("MOSS-TTS returned no audio chunks for pause-marked text")

        elapsed = time.perf_counter() - started
        samples = int(audio.shape[0])
        duration = samples / float(sample_rate)
        result = RuntimeGenerationResult(
            audio=audio,
            sample_rate=sample_rate,
            samples=samples,
            token_count=token_count,
            audio_duration=_audio_duration_text(samples, sample_rate),
            real_time_factor=elapsed / duration if duration else 0.0,
            processing_time_seconds=elapsed,
            peak_memory_usage=peak_memory_usage,
        )
        response = TTSResponse(
            output="",
            model=request.model or self.model_ref,
            sample_rate=sample_rate,
            samples=samples,
            token_count=token_count,
            audio_duration=result.audio_duration,
            real_time_factor=result.real_time_factor,
            processing_time_seconds=elapsed,
            peak_memory_usage=peak_memory_usage,
        )
        return result, response


def generate_to_file(
    request: TTSRequest,
    *,
    model_ref: str = DEFAULT_MODEL_ID,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> TTSResponse:
    from mlx_audio.audio_io import write

    runtime = TTSRuntime(model_ref=request.model or model_ref)
    result, response = runtime.generate(request)
    output_path = request.output_path(output_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write(output_path, _to_numpy(result.audio), int(result.sample_rate), request.format)
    response.output = str(output_path.resolve())
    return response
