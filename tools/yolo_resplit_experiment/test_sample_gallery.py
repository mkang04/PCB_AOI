import importlib.util
from pathlib import Path
import tempfile
import unittest

from PIL import Image

spec = importlib.util.spec_from_file_location("sample_gallery", Path(__file__).with_name("3_sample_gallery.py"))
gallery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gallery)


class SampleGalleryTest(unittest.TestCase):
    def test_samples_include_fallback_and_errors_without_duplicates(self):
        images = [dict(id=str(i), model="warped" if i < 15 else "aligned", predictions=[])
                  for i in range(30)]
        scores = {str(i): dict(tp=1, fp=int(i == 29), fn=0) for i in range(30)}
        records = {str(i): dict(truth=[dict(class_id=1)]) for i in range(30)}
        selected = gallery.select_samples(images, scores, records)
        ids = [r["id"] for r in selected]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(set(map(str, range(15))) <= set(ids))
        self.assertIn("29", ids)

    def test_panel_verifies_image_and_embeds_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            Image.new("RGB", (64, 64), "white").save(path)
            original = path.read_bytes()
            record = dict(id="sample", width=64, height=64, truth=[dict(bbox=[5, 5, 25, 25], class_id=1)],
                          image_sha256=gallery.file_hash(path))
            html = gallery.panel(path, record, [dict(bbox=[6, 6, 26, 26], class_id=1, score=.8)], "<sample>")
            self.assertIn("&lt;sample&gt;", html)
            self.assertIn("data:image/png;base64,", html)
            self.assertEqual(path.read_bytes(), original)
            record["image_sha256"] = "wrong"
            with self.assertRaises(ValueError):
                gallery.panel(path, record, [], "sample")

    def test_missing_aligned_image_is_recreated_only_if_hash_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            warped = root / "warped.png"
            Image.new("L", (32, 32), "white").save(warped)
            record = dict(id="sample", width=32, height=32, truth=[], image_sha256=gallery.file_hash(warped))
            source = gallery.cv2.imdecode(gallery.np.frombuffer(warped.read_bytes(), dtype=gallery.np.uint8), 0)
            encoded = gallery.cv2.imencode(".png", source)[1].tobytes()
            aligned = dict(record, image_sha256=gallery.hashlib.sha256(encoded).hexdigest(),
                           alignment=dict(H=gallery.np.eye(3).tolist()))
            html = gallery.aligned_panel(root / "missing.png", aligned, warped, record, [])
            self.assertIn("data:image/png;base64,", html)
            self.assertFalse((root / "missing.png").exists())
            aligned["image_sha256"] = "wrong"
            with self.assertRaises(ValueError):
                gallery.aligned_panel(root / "missing.png", aligned, warped, record, [])


if __name__ == "__main__":
    unittest.main()
