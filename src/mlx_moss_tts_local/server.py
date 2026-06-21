from __future__ import annotations

import argparse
import io
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .constants import DEFAULT_MODEL_ID
from .runtime import TTSRuntime, _to_numpy
from .schema import TTSRequest

APP_DIR = Path(__file__).resolve().parents[2]
WEBUI_DIR = APP_DIR / "webui"
OUTPUT_DIR = APP_DIR / "outputs" / "api"


def create_app(model_ref: str = DEFAULT_MODEL_ID) -> FastAPI:
    app = FastAPI(title="MLX MOSS-TTS Local Transformer v1.5")
    runtime = TTSRuntime(model_ref=model_ref)

    if WEBUI_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEBUI_DIR)), name="static")

    @app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "pass",
                "model": runtime.model_ref,
                "webui": WEBUI_DIR.exists(),
            }
        )

    @app.get("/")
    def index() -> HTMLResponse:
        index_path = WEBUI_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h1>MLX MOSS-TTS Local Transformer</h1>")
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @app.post("/v1/audio/speech")
    @app.post("/audio/speech")
    def speech(request: TTSRequest) -> Response:
        try:
            result, meta = runtime.generate(request)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        from mlx_audio.audio_io import write

        if request.output:
            output_path = Path(request.output).expanduser()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            write(output_path, _to_numpy(result.audio), int(result.sample_rate), request.format)
            meta.output = str(output_path.resolve())
            return JSONResponse(meta.model_dump())

        suffix = f".{request.format}"
        with tempfile.NamedTemporaryFile(
            dir=OUTPUT_DIR.mkdir(parents=True, exist_ok=True) or OUTPUT_DIR,
            suffix=suffix,
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
        write(tmp_path, _to_numpy(result.audio), int(result.sample_rate), request.format)
        return FileResponse(
            tmp_path,
            media_type=f"audio/{request.format}",
            filename=f"moss_tts.{request.format}",
            headers={
                "X-MOSS-TTS-Meta": meta.model_dump_json(),
            },
        )

    @app.post("/v1/audio/speech.json")
    def speech_json(request: TTSRequest) -> JSONResponse:
        output = request.output or str(OUTPUT_DIR / f"moss_tts.{request.format}")
        request.output = output
        response = speech(request)
        if isinstance(response, JSONResponse):
            return response
        return JSONResponse({"output": output, "status": "pass"})

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve MOSS-TTS Local Transformer on MLX.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--reload", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    import uvicorn

    app = create_app(model_ref=args.model)
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
