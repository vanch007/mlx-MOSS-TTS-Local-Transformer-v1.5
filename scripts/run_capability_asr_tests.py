from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "MOSS-TTS-Local-Transformer-v1.5"
DEFAULT_QWEN_ASR = Path(
    "/Users/vanch/.cache/huggingface/hub/models--mlx-community--Qwen3-ASR-0.6B-8bit/"
    "snapshots/89e96d92ba34aca20b3e29fb10cc284097d1219f"
)
DEFAULT_ASR_PYTHON = Path("/Users/vanch/.codex/envs/bluestone-mlx-audio/bin/python")


@dataclass
class CapabilityCase:
    name: str
    capability: str
    expected_text: str
    language: str
    request: dict[str, Any]


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\[[^\]]+\]", "", text)
    text = re.sub(r"\$\{token:\d+\}", "", text)
    text = re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE)
    return text


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (0 if ca == cb else 1),
                )
            )
        previous = current
    return previous[-1]


def _similarity(expected: str, actual: str) -> dict[str, Any]:
    expected_norm = _normalize_text(expected)
    actual_norm = _normalize_text(actual)
    distance = _levenshtein(expected_norm, actual_norm)
    denom = max(1, len(expected_norm))
    cer = distance / denom
    return {
        "expected_normalized": expected_norm,
        "actual_normalized": actual_norm,
        "edit_distance": distance,
        "cer": round(cer, 4),
        "content_similarity": round(max(0.0, 1.0 - cer), 4),
        "content_pass": cer <= 0.35,
    }


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / float(wav.getframerate())


def _safe_case_text(case: CapabilityCase) -> str:
    text = str(case.request.get("text") or case.request.get("input") or "")
    return text.replace("\n", " ")


def _markdown_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _audio_link(path: str | None) -> str:
    if not path:
        return "missing"
    return f"[wav]({path})"


def capability_cases(reference_audio: Path) -> list[CapabilityCase]:
    return [
        CapabilityCase(
            name="direct_chinese",
            capability="direct TTS",
            expected_text="你好，这是本地语音测试。",
            language="Chinese",
            request={
                "text": "你好，这是本地语音测试。",
                "language": "Chinese",
                "max_tokens": 40,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        ),
        CapabilityCase(
            name="direct_english",
            capability="English synthesis",
            expected_text="This is a local speech test.",
            language="English",
            request={
                "text": "This is a local speech test.",
                "language": "English",
                "max_tokens": 48,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        ),
        CapabilityCase(
            name="code_switch",
            capability="multilingual code-switching",
            expected_text="你好 MOSS local test.",
            language="Chinese",
            request={
                "text": "你好 MOSS local test.",
                "language": "Chinese",
                "max_tokens": 48,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        ),
        CapabilityCase(
            name="pause_markup",
            capability="pause markup passthrough",
            expected_text="你好。请稍等。继续测试。",
            language="Chinese",
            request={
                "text": "你好。[pause 0.2s]请稍等。继续测试。",
                "language": "Chinese",
                "max_tokens": 48,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        ),
        CapabilityCase(
            name="duration_tokens",
            capability="duration/token control",
            expected_text="短句测试。",
            language="Chinese",
            request={
                "text": "短句测试。",
                "language": "Chinese",
                "tokens": 12,
                "max_tokens": 12,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        ),
        CapabilityCase(
            name="style_fields",
            capability="instruction/quality fields",
            expected_text="请平静地说这一句。",
            language="Chinese",
            request={
                "text": "请平静地说这一句。",
                "language": "Chinese",
                "instruction": "speak calmly",
                "quality": "studio",
                "max_tokens": 40,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        ),
        CapabilityCase(
            name="sound_ambient_fields",
            capability="sound_event/ambient_sound fields",
            expected_text="环境字段测试。",
            language="Chinese",
            request={
                "text": "环境字段测试。",
                "language": "Chinese",
                "sound_event": "none",
                "ambient_sound": "none",
                "max_tokens": 20,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        ),
        CapabilityCase(
            name="voice_clone_reference",
            capability="zero-shot voice cloning path",
            expected_text="参考声音测试。",
            language="Chinese",
            request={
                "text": "参考声音测试。",
                "language": "Chinese",
                "ref_audio": str(reference_audio),
                "ref_text": "你好，这是本地语音测试。",
                "max_tokens": 40,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        ),
        CapabilityCase(
            name="continuation_reference",
            capability="continuation mode",
            expected_text="继续说下一句。",
            language="Chinese",
            request={
                "text": "继续说下一句。",
                "language": "Chinese",
                "mode": "continuation",
                "ref_audio": str(reference_audio),
                "ref_text": "你好，这是本地语音测试。",
                "max_tokens": 48,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        ),
        CapabilityCase(
            name="streaming_generation",
            capability="streaming generation",
            expected_text="流式生成测试。",
            language="Chinese",
            request={
                "text": "流式生成测试。",
                "language": "Chinese",
                "stream": True,
                "streaming_interval": 0.1,
                "max_tokens": 40,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        ),
        CapabilityCase(
            name="official_aliases",
            capability="OpenAI/SGLang-compatible aliases",
            expected_text="别名接口测试。",
            language="Chinese",
            request={
                "input": "别名接口测试。",
                "language": "Chinese",
                "instructions": "speak clearly",
                "duration_tokens": 18,
                "references": [
                    {
                        "audio_path": str(reference_audio),
                        "text": "你好，这是本地语音测试。",
                    }
                ],
                "max_tokens": 32,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        ),
        CapabilityCase(
            name="sampling_controls",
            capability="sampling controls passthrough",
            expected_text="采样参数测试。",
            language="Chinese",
            request={
                "text": "采样参数测试。",
                "language": "Chinese",
                "max_tokens": 40,
                "do_sample": True,
                "text_temperature": 1.0,
                "text_top_p": 1.0,
                "text_top_k": 50,
                "audio_temperature": 1.7,
                "audio_top_p": 0.8,
                "audio_top_k": 25,
                "audio_repetition_penalty": 1.0,
                "seed": 7,
            },
        ),
    ]


def run_asr(
    *,
    audio_path: Path,
    output_stem: Path,
    language: str,
    asr_python: Path,
    asr_model: Path,
) -> tuple[dict[str, Any], float]:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(asr_python),
        "-m",
        "mlx_audio.stt.generate",
        "--model",
        str(asr_model),
        "--audio",
        str(audio_path),
        "--output-path",
        str(output_stem),
        "--format",
        "json",
        "--language",
        language,
        "--max-tokens",
        "128",
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr or completed.stdout)
    output_json = output_stem.with_suffix(".json")
    return json.loads(output_json.read_text(encoding="utf-8")), elapsed


def markdown_report(results: list[dict[str, Any]], *, warmup: dict[str, Any]) -> str:
    lines = [
        "# MOSS-TTS Capability ASR Report",
        "",
        f"- Warmup: `{warmup['status']}`; model load/cold-start generation is excluded from case RTF.",
        "",
        "| capability | case | audio | status | CER | similarity | gen RTF | ASR RTF | expected | ASR text |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for item in results:
        lines.append(
            "| {capability} | {name} | {audio} | {status} | {cer} | {sim} | {gen_rtf} | {asr_rtf} | {expected} | {actual} |".format(
                capability=_markdown_escape(item["capability"]),
                name=_markdown_escape(item["name"]),
                audio=_audio_link(item["generation"].get("audio_path")),
                status=item["status"],
                cer=item["content"]["cer"],
                sim=item["content"]["content_similarity"],
                gen_rtf=item["generation"]["real_time_factor"],
                asr_rtf=item["asr"]["real_time_factor"],
                expected=_markdown_escape(item["expected_text"]),
                actual=_markdown_escape(item["asr"]["text"]),
            )
        )
    lines.extend(["", "## Audio Preview", ""])
    for item in results:
        audio_path = item["generation"].get("audio_path")
        if not audio_path:
            continue
        lines.extend(
            [
                f"### {item['name']} ({item['status']})",
                "",
                f"<audio controls src=\"{audio_path}\"></audio>",
                "",
                f"- Expected: `{_markdown_escape(item['expected_text'])}`",
                f"- ASR: `{_markdown_escape(item['asr']['text'])}`",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def run_tts_case(
    *,
    case: CapabilityCase,
    payload: dict[str, Any],
    runtime: Any,
    write_audio: Any,
    to_numpy: Any,
    request_type: Any,
    default_output_dir: Path,
) -> tuple[Any, float, float, Path]:
    started = time.perf_counter()
    request = request_type(**payload)
    result, response = runtime.generate(request)
    audio_path = request.output_path(default_output_dir)
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    write_audio(audio_path, to_numpy(result.audio), int(result.sample_rate), request.format)
    response.output = str(audio_path.resolve())
    generation_elapsed = time.perf_counter() - started
    audio_duration = _wav_duration(audio_path)
    return response, generation_elapsed, audio_duration, audio_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate each MOSS-TTS capability case, run local ASR, and report content accuracy plus RTF."
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--asr-python", default=str(DEFAULT_ASR_PYTHON))
    parser.add_argument("--asr-model", default=str(DEFAULT_QWEN_ASR))
    parser.add_argument(
        "--output-dir", default=str(PROJECT_ROOT / "outputs" / "capability_asr")
    )
    parser.add_argument(
        "--report-json",
        default=str(PROJECT_ROOT / "reports" / "capability_asr_report.json"),
    )
    parser.add_argument(
        "--report-md",
        default=str(PROJECT_ROOT / "reports" / "capability_asr_report.md"),
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Disable cold-start warmup generation before measured cases.",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(SRC_ROOT))
    from mlx_audio.audio_io import write
    from mlx_moss_tts_local.runtime import TTSRuntime, _to_numpy
    from mlx_moss_tts_local.schema import TTSRequest

    output_dir = Path(args.output_dir)
    audio_dir = output_dir / "audio"
    asr_dir = output_dir / "asr"
    audio_dir.mkdir(parents=True, exist_ok=True)
    reference_audio = audio_dir / "direct_chinese.wav"
    cases = capability_cases(reference_audio)
    if args.limit is not None:
        cases = cases[: args.limit]
    runtime = TTSRuntime(model_ref=args.model)
    warmup: dict[str, Any] = {"status": "skipped"}
    if not args.no_warmup and cases:
        warmup_case = cases[0]
        warmup_payload = dict(warmup_case.request)
        warmup_payload["output"] = str(audio_dir / "_warmup.wav")
        try:
            _, warmup_elapsed, warmup_duration, warmup_path = run_tts_case(
                case=warmup_case,
                payload=warmup_payload,
                runtime=runtime,
                write_audio=write,
                to_numpy=_to_numpy,
                request_type=TTSRequest,
                default_output_dir=PROJECT_ROOT / "outputs" / "capability_asr",
            )
            warmup = {
                "status": "pass",
                "elapsed_seconds": round(warmup_elapsed, 4),
                "audio_duration_seconds": round(warmup_duration, 4),
                "real_time_factor": round(warmup_elapsed / warmup_duration, 4)
                if warmup_duration
                else None,
                "audio_path": str(warmup_path.resolve()),
            }
        except Exception as exc:
            warmup = {"status": "fail", "error": str(exc)}

    results: list[dict[str, Any]] = []
    for case in cases:
        payload = dict(case.request)
        payload["output"] = str(audio_dir / f"{case.name}.wav")
        started = time.perf_counter()
        status = "pass"
        error = None
        try:
            response, generation_elapsed, audio_duration, audio_path = run_tts_case(
                case=case,
                payload=payload,
                runtime=runtime,
                write_audio=write,
                to_numpy=_to_numpy,
                request_type=TTSRequest,
                default_output_dir=PROJECT_ROOT / "outputs" / "capability_asr",
            )
            asr_json, asr_elapsed = run_asr(
                audio_path=audio_path,
                output_stem=asr_dir / case.name,
                language=case.language,
                asr_python=Path(args.asr_python),
                asr_model=Path(args.asr_model),
            )
            actual_text = str(asr_json.get("text", "")).strip()
            content = _similarity(case.expected_text, actual_text)
            if not content["content_pass"]:
                status = "fail"
        except Exception as exc:
            generation_elapsed = time.perf_counter() - started
            audio_duration = 0.0
            response = None
            asr_elapsed = 0.0
            actual_text = ""
            content = _similarity(case.expected_text, actual_text)
            status = "fail"
            error = str(exc)

        results.append(
            {
                "name": case.name,
                "capability": case.capability,
                "status": status,
                "expected_text": case.expected_text,
                "input_text": _safe_case_text(case),
                "request": payload,
                "generation": {
                    "audio_path": str(Path(response.output).resolve())
                    if response
                    else None,
                    "elapsed_seconds": round(generation_elapsed, 4),
                    "audio_duration_seconds": round(audio_duration, 4),
                    "real_time_factor": round(
                        generation_elapsed / audio_duration, 4
                    )
                    if audio_duration
                    else None,
                    "model_reported": response.model_dump() if response else None,
                },
                "asr": {
                    "text": actual_text,
                    "elapsed_seconds": round(asr_elapsed, 4),
                    "real_time_factor": round(asr_elapsed / audio_duration, 4)
                    if audio_duration
                    else None,
                },
                "content": content,
                "error": error,
            }
        )

    report = {
        "status": "pass" if all(item["status"] == "pass" for item in results) else "fail",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "asr_model": str(Path(args.asr_model)),
        "asr_python": str(Path(args.asr_python)),
        "model": str(Path(args.model)),
        "pass_threshold": {"cer_lte": 0.35},
        "warmup": warmup,
        "results": results,
    }
    report_json = Path(args.report_json)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    Path(args.report_md).write_text(
        markdown_report(results, warmup=warmup), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
