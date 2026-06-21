from __future__ import annotations

import argparse
import json
from pathlib import Path

from .constants import DEFAULT_MODEL_ID, DEFAULT_OUTPUT_DIR
from .runtime import generate_to_file
from .schema import TTSRequest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate speech with MOSS-TTS-Local-Transformer-v1.5 on MLX."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--text", required=True)
    parser.add_argument("--language")
    parser.add_argument("--ref-audio")
    parser.add_argument("--ref-text")
    parser.add_argument(
        "--mode", choices=["generation", "continuation"], default="generation"
    )
    parser.add_argument("--output")
    parser.add_argument("--format", default="wav")
    parser.add_argument("--instruction")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--quality")
    parser.add_argument("--sound-event")
    parser.add_argument("--ambient-sound")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--text-temperature", type=float, default=1.0)
    parser.add_argument("--text-top-p", type=float, default=1.0)
    parser.add_argument("--text-top-k", type=int, default=50)
    parser.add_argument("--audio-temperature", type=float, default=1.7)
    parser.add_argument("--audio-top-p", type=float, default=0.8)
    parser.add_argument("--audio-top-k", type=int, default=25)
    parser.add_argument("--audio-repetition-penalty", type=float, default=1.0)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--streaming-interval", type=float, default=2.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--extra-json",
        help="JSON object of additional mlx_audio MOSS generate kwargs to pass through.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    request = TTSRequest(
        model=args.model,
        text=args.text,
        language=args.language,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        mode=args.mode,
        output=args.output,
        format=args.format,
        instruction=args.instruction,
        tokens=args.tokens,
        quality=args.quality,
        sound_event=args.sound_event,
        ambient_sound=args.ambient_sound,
        max_tokens=args.max_tokens,
        do_sample=args.do_sample,
        text_temperature=args.text_temperature,
        text_top_p=args.text_top_p,
        text_top_k=args.text_top_k,
        audio_temperature=args.audio_temperature,
        audio_top_p=args.audio_top_p,
        audio_top_k=args.audio_top_k,
        audio_repetition_penalty=args.audio_repetition_penalty,
        stream=args.stream,
        streaming_interval=args.streaming_interval,
        seed=args.seed,
        **(json.loads(args.extra_json) if args.extra_json else {}),
    )
    response = generate_to_file(
        request,
        model_ref=args.model,
        output_dir=Path(args.output_dir).expanduser(),
    )
    print(json.dumps(response.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
