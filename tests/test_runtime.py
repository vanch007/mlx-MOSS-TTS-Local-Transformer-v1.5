import json
import tempfile
import unittest
from pathlib import Path

from mlx_moss_tts_local.runtime import _missing_audio_tokenizer_shards


class AudioTokenizerPreflightTests(unittest.TestCase):
    def test_reports_missing_shards_declared_by_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}),
                encoding="utf-8",
            )
            (root / "one.safetensors").touch()

            self.assertEqual(_missing_audio_tokenizer_shards(root), ["two.safetensors"])


if __name__ == "__main__":
    unittest.main()
