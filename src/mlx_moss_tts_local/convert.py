from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download

from .constants import DEFAULT_MODEL_ID
from .env import sanitize_proxy_env_for_hf

DEFAULT_AUDIO_TOKENIZER_ID = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
CONFIG_FILES = [
    "*.json",
    "*.py",
    "*.jinja",
    "*.txt",
    "*.md",
    "vocab.json",
    "merges.txt",
]
WEIGHT_FILES = ["*.safetensors", "*.safetensors.index.json"]


def _copy_snapshot(snapshot_dir: Path, output_dir: Path) -> list[str]:
    copied: list[str] = []
    for source in snapshot_dir.rglob("*"):
        if source.is_dir():
            continue
        rel = source.relative_to(snapshot_dir)
        target = output_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        shutil.copy2(source, target)
        copied.append(str(rel))
    return sorted(copied)


def fetch_model(
    *,
    model_id: str,
    output_dir: Path,
    revision: str | None = None,
    skip_weights: bool = False,
) -> dict[str, Any]:
    sanitize_proxy_env_for_hf()
    allow_patterns = CONFIG_FILES if skip_weights else CONFIG_FILES + WEIGHT_FILES
    snapshot = Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=allow_patterns,
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    copied = _copy_snapshot(snapshot, output_dir)

    api = HfApi()
    info = api.model_info(model_id, revision=revision, files_metadata=True)
    siblings = [s.rfilename for s in info.siblings]
    missing_core = [
        name
        for name in [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "modeling_moss_tts.py",
            "processing_moss_tts.py",
        ]
        if name not in siblings
    ]
    has_weights = any(name.endswith(".safetensors") for name in copied)

    audit = {
        "model_id": model_id,
        "revision": revision or getattr(info, "sha", None),
        "output_dir": str(output_dir.resolve()),
        "skip_weights": skip_weights,
        "copied_files": copied,
        "source_files": sorted(siblings),
        "missing_core_files": missing_core,
        "has_weights": has_weights,
        "status": "pending" if skip_weights or not has_weights else "pass",
        "notes": [
            "Original Hugging Face files are preserved.",
            "No destructive key rewrite is performed; mlx_audio loads safetensors directly for this architecture.",
            "Full audio parity remains pending until generation is run against local weights.",
        ],
    }
    audit_path = output_dir / "mlx_conversion_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    return audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Materialize and audit MOSS-TTS-Local-Transformer-v1.5 for MLX."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--audio-tokenizer-id", default=DEFAULT_AUDIO_TOKENIZER_ID)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--skip-weights", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    audit = fetch_model(
        model_id=args.model_id,
        output_dir=Path(args.output_dir).expanduser(),
        revision=args.revision,
        skip_weights=args.skip_weights,
    )
    audit["audio_tokenizer_id"] = args.audio_tokenizer_id
    audit_path = Path(args.output_dir).expanduser() / "mlx_conversion_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
