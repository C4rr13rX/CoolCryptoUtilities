import json
import tempfile
import unittest
import wave
from pathlib import Path

from PIL import Image

from tools.agent_walkthrough.render import _caption_cues, validate_manifest


class WalkthroughManifestTests(unittest.TestCase):
    def test_caption_cues_cover_narration_duration(self):
        cues = _caption_cues("Choose a period. Review the summary and export.", 4.0, max_words=3)
        self.assertEqual(cues[0][0], 0.0)
        self.assertEqual(cues[-1][1], 4.0)
        self.assertGreaterEqual(len(cues), 2)

    def test_manifest_requires_real_local_image_and_caption_text(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (320, 180), "white").save(root / "screen.png")
            with wave.open(str(root / "voice.wav"), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(b"\0\0" * 1600)
            manifest = {
                "product": "Demo",
                "scenes": [{"image": "screen.png", "audio": "voice.wav",
                            "narration_text": "Review this screenshot."}],
            }
            path = root / "scenes.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(validate_manifest(path)["product"], "Demo")
            manifest["scenes"][0].pop("narration_text")
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no narration text"):
                validate_manifest(path)

    def test_real_wav_caption_edges_follow_voiced_region(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "speech.wav"
            # 0.2s silence, 0.6s voiced tone, then 0.2s silence.
            import numpy as np
            rate = 16000
            silence = np.zeros(3200, dtype="<i2")
            voiced = (np.sin(np.arange(9600) * (2 * np.pi * 220 / rate)) * 9000).astype("<i2")
            with wave.open(str(path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(rate)
                stream.writeframes(silence.tobytes() + voiced.tobytes() + silence.tobytes())
            cues = _caption_cues("Speak this clearly now", 1.0, path, max_words=2)
            self.assertEqual(len(cues), 2)
            self.assertGreater(cues[0][0], 0.0)
            self.assertLess(cues[0][1], 0.8)
            self.assertLess(cues[-1][1], 1.0)


if __name__ == "__main__":
    unittest.main()
