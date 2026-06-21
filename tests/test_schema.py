from pathlib import Path

from mlx_moss_tts_local.schema import TTSRequest


def test_request_output_path_defaults_to_wav(tmp_path: Path):
    request = TTSRequest(text="hello")

    assert request.output_path(tmp_path) == tmp_path / "moss_tts.wav"


def test_request_preserves_moss_prompt_fields():
    request = TTSRequest(
        text="hello [pause 1.0s]",
        language="English",
        instruction="speak calmly",
        tokens=128,
        quality="high",
        sound_event="None",
        ambient_sound="None",
    )

    assert request.language == "English"
    assert request.instruction == "speak calmly"
    assert request.tokens == 128
    assert "[pause 1.0s]" in request.text


def test_request_normalizes_sglang_aliases():
    request = TTSRequest(
        input="hello",
        instructions="speak calmly",
        token_count=24,
        response_format="flac",
        references=[
            {
                "audio_path": "/tmp/ref.wav",
                "text": "reference text",
            }
        ],
    )

    assert request.text == "hello"
    assert request.instruction == "speak calmly"
    assert request.tokens == 24
    assert request.format == "flac"
    assert request.ref_audio == "/tmp/ref.wav"
    assert request.ref_text == "reference text"
    assert request.passthrough_extra() == {}


def test_request_normalizes_multiple_references():
    request = TTSRequest(
        input="hello",
        duration_tokens=32,
        references=[
            {"audio_path": "/tmp/one.wav", "text": "one"},
            {"audio_path": "/tmp/two.wav", "text": "two"},
        ],
    )

    assert request.ref_audio == ["/tmp/one.wav", "/tmp/two.wav"]
    assert request.ref_text == ["one", "two"]
    assert request.tokens == 32
