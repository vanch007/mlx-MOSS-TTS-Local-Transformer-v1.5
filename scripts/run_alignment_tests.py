from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
MODEL_DIR = PROJECT_ROOT / "models" / "MOSS-TTS-Local-Transformer-v1.5"
MLX_AUDIO_MOSS = Path("/Users/vanch/mlx-audio/mlx_audio/tts/models/moss_tts/moss_tts.py")


def _import_project() -> None:
    sys.path.insert(0, str(SRC_ROOT))


def _function_args(path: Path, class_name: str | None, function_name: str) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body: list[ast.stmt] = tree.body
    if class_name:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                body = node.body
                break
        else:
            return []

    for node in body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            return [arg.arg for arg in node.args.args if arg.arg != "self"]
    return []


def _kwargs_get_keys(path: Path, function_name: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    match = re.search(
        rf"^\s{{4}}def {re.escape(function_name)}\(.*?(?=^\s{{4}}def |\Z)",
        text,
        flags=re.S | re.M,
    )
    if not match:
        return []
    return sorted(set(re.findall(r'kwargs\.get\("([^"]+)"', match.group(0))))


def inspect_parameter_surface() -> dict[str, Any]:
    _import_project()
    from mlx_moss_tts_local.schema import TTSRequest

    official_model_args = _function_args(
        MODEL_DIR / "modeling_moss_tts.py", "MossTTSLocalModel", "generate"
    )
    official_processor_args = _function_args(
        MODEL_DIR / "processing_moss_tts.py",
        "MossTTSLocalProcessor",
        "build_user_message",
    )
    mlx_generate_args = _function_args(MLX_AUDIO_MOSS, "Model", "generate")
    mlx_kwargs = _kwargs_get_keys(MLX_AUDIO_MOSS, "generate")
    schema_fields = sorted(TTSRequest.model_fields)

    expected_fields = sorted(
        {
            "text",
            "language",
            "ref_audio",
            "ref_text",
            "mode",
            "instruction",
            "tokens",
            "quality",
            "sound_event",
            "ambient_sound",
            "max_tokens",
            "do_sample",
            "text_temperature",
            "text_top_p",
            "text_top_k",
            "audio_temperature",
            "audio_top_p",
            "audio_top_k",
            "audio_repetition_penalty",
            "stream",
            "streaming_interval",
            "response_format",
            "stream_format",
        }
    )
    missing_schema_fields = [field for field in expected_fields if field not in schema_fields]

    alias_request = TTSRequest(
        input="alias text",
        instructions="calm",
        duration_tokens=8,
        response_format="flac",
        references=[{"audio_path": "/tmp/ref.wav", "text": "ref"}],
    )

    return {
        "status": "pass" if not missing_schema_fields else "fail",
        "official_model_generate_args": official_model_args,
        "official_processor_build_user_message_args": official_processor_args,
        "mlx_audio_generate_args": mlx_generate_args,
        "mlx_audio_generate_kwargs": mlx_kwargs,
        "wrapper_schema_fields": schema_fields,
        "expected_wrapper_fields": expected_fields,
        "missing_schema_fields": missing_schema_fields,
        "alias_smoke": {
            "status": "pass",
            "text": alias_request.text,
            "instruction": alias_request.instruction,
            "tokens": alias_request.tokens,
            "format": alias_request.format,
            "ref_audio": alias_request.ref_audio,
            "ref_text": alias_request.ref_text,
            "extra": alias_request.passthrough_extra(),
        },
    }


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def _wav_info(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        sample_rate = wav.getframerate()
        return {
            "channels": wav.getnchannels(),
            "sample_rate": sample_rate,
            "frames": frames,
            "duration_seconds": round(frames / float(sample_rate), 3),
        }


def run_api_matrix(api_url: str, output_dir: Path) -> list[dict[str, Any]]:
    cases = [
        {
            "name": "official_alias_input_reference",
            "payload": {
                "input": "你好。",
                "language": "Chinese",
                "references": [
                    {
                        "audio_path": str(PROJECT_ROOT / "outputs" / "smoke_zh.wav"),
                        "text": "你好。",
                    }
                ],
                "max_tokens": 1,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        },
        {
            "name": "style_duration_markup",
            "payload": {
                "text": "你好[pause 0.1s]。",
                "language": "Chinese",
                "instructions": "speak calmly",
                "token_count": 1,
                "quality": "studio",
                "sound_event": "none",
                "ambient_sound": "none",
                "max_tokens": 1,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        },
        {
            "name": "sampling_alias_passthrough",
            "payload": {
                "text": "Hello.",
                "language": "English",
                "max_tokens": 1,
                "temperature": 1.7,
                "top_p": 0.8,
                "top_k": 25,
                "repetition_penalty": 1.0,
            },
        },
        {
            "name": "continuation_reference",
            "payload": {
                "text": "再见。",
                "language": "Chinese",
                "mode": "continuation",
                "ref_audio": str(PROJECT_ROOT / "outputs" / "smoke_zh.wav"),
                "ref_text": "你好。",
                "max_tokens": 1,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        },
        {
            "name": "streaming_extra_controls",
            "payload": {
                "text": "你好。",
                "language": "Chinese",
                "stream": True,
                "streaming_interval": 0.1,
                "streaming_first_chunk_frames": 2,
                "streaming_context_frames": 0,
                "max_tokens": 2,
                "text_temperature": 0,
                "audio_temperature": 0,
            },
        },
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for case in cases:
        output = output_dir / f"{case['name']}.wav"
        payload = dict(case["payload"])
        payload["output"] = str(output)
        started = time.perf_counter()
        try:
            response = _post_json(api_url, payload)
            wav_info = _wav_info(output)
            results.append(
                {
                    "name": case["name"],
                    "status": "pass",
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                    "response": response,
                    "wav": wav_info,
                }
            )
        except (OSError, urllib.error.URLError, urllib.error.HTTPError, ValueError) as exc:
            results.append(
                {
                    "name": case["name"],
                    "status": "fail",
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                    "error": str(exc),
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MOSS-TTS wrapper alignment tests.")
    parser.add_argument("--api-url", default=None)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "reports" / "alignment_report.json"),
    )
    parser.add_argument(
        "--audio-output-dir",
        default=str(PROJECT_ROOT / "outputs" / "alignment"),
    )
    args = parser.parse_args()

    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "parameter_surface": inspect_parameter_surface(),
        "api_matrix": {
            "status": "pending",
            "reason": "run with --api-url to exercise local HTTP generation",
        },
    }

    if args.api_url:
        matrix = run_api_matrix(args.api_url, Path(args.audio_output_dir))
        report["api_matrix"] = {
            "status": "pass"
            if all(item["status"] == "pass" for item in matrix)
            else "fail",
            "cases": matrix,
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
