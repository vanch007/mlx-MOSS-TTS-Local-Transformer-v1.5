from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


AUDIO_FORMATS = {"wav", "flac", "mp3", "ogg", "opus", "webm"}


class TTSRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    text: str = Field(..., min_length=1)
    model: str | None = None
    language: str | None = None
    ref_audio: str | list[str] | None = None
    ref_text: str | list[str] | None = None
    mode: Literal["generation", "continuation"] = "generation"
    output: str | None = None
    format: Literal["wav", "flac", "mp3", "ogg", "opus", "webm"] = "wav"
    response_format: (
        Literal["wav", "flac", "mp3", "ogg", "opus", "webm", "pcm"] | None
    ) = None
    stream_format: str | None = None

    instruction: str | None = None
    tokens: int | None = None
    quality: str | None = None
    sound_event: str | None = None
    ambient_sound: str | None = None

    max_tokens: int = Field(4096, ge=1)
    do_sample: bool = True
    text_temperature: float = Field(1.0, ge=0.0)
    text_top_p: float = Field(1.0, ge=0.0, le=1.0)
    text_top_k: int = Field(50, ge=0)
    audio_temperature: float = Field(1.7, ge=0.0)
    audio_top_p: float = Field(0.8, ge=0.0, le=1.0)
    audio_top_k: int = Field(25, ge=0)
    audio_repetition_penalty: float = Field(1.0, ge=0.0)
    stream: bool = False
    streaming_interval: float = Field(2.0, gt=0.0)
    seed: int | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_compat_aliases(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value

        data = dict(value)

        if "text" not in data and data.get("input") is not None:
            data["text"] = data["input"]
        data.pop("input", None)

        if "instruction" not in data and data.get("instructions") is not None:
            data["instruction"] = data["instructions"]
        data.pop("instructions", None)

        if "tokens" not in data:
            if data.get("token_count") is not None:
                data["tokens"] = data["token_count"]
            elif data.get("duration_tokens") is not None:
                data["tokens"] = data["duration_tokens"]
        data.pop("token_count", None)
        data.pop("duration_tokens", None)

        response_format = data.get("response_format")
        if (
            "format" not in data
            and isinstance(response_format, str)
            and response_format in AUDIO_FORMATS
        ):
            data["format"] = response_format

        references = data.pop("references", None)
        if isinstance(references, list) and references:
            audio_values: list[str] = []
            text_values: list[str] = []
            for item in references:
                if not isinstance(item, dict):
                    continue
                audio = (
                    item.get("audio_path")
                    or item.get("audio")
                    or item.get("path")
                    or item.get("url")
                )
                if audio is not None:
                    audio_values.append(str(audio))
                text = item.get("text") or item.get("transcript")
                if text is not None:
                    text_values.append(str(text))

            if "ref_audio" not in data and audio_values:
                data["ref_audio"] = (
                    audio_values[0] if len(audio_values) == 1 else audio_values
                )
            if "ref_text" not in data and text_values:
                data["ref_text"] = (
                    text_values[0] if len(text_values) == 1 else text_values
                )

        return data

    def output_path(self, default_dir: Path) -> Path:
        if self.output:
            return Path(self.output).expanduser()
        default_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = "moss_tts"
        return default_dir / f"{safe_stem}.{self.format}"

    def passthrough_extra(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class TTSResponse(BaseModel):
    output: str
    model: str
    sample_rate: int
    samples: int
    token_count: int | None = None
    audio_duration: str | None = None
    real_time_factor: float | None = None
    processing_time_seconds: float | None = None
    peak_memory_usage: float | None = None
    status: Literal["pass", "pending"] = "pass"
