from copy import deepcopy
import importlib
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from streamlit.testing.v1 import AppTest

from detection_experiment import CLASS_NAMES, digest, file_hash, prediction_bundle, write_json

dashboard = importlib.import_module("5-5_yolo_inspection")


class YoloDashboardTest(unittest.TestCase):
    def fixture(self, root):
        records = []
        for key, split, method in (("val", "val", "automatic"), ("auto", "test", "automatic"), ("fallback", "test", "manual")):
            relative = f"{split}/images/{key}.png"
            for variant in ("warped_inverse_H", "aligned_H"):
                path = root / "dataset/DeepPCB-resplit" / variant / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("L", (32, 32), "white").save(path)
            records.append(dict(id=key, split=split, width=32, height=32, image=relative, image_sha256=file_hash(path),
                truth=[dict(bbox=[5, 5, 20, 20], class_id=1)], alignment=dict(method=method,
                H=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], H_direction="warped_to_reference")))
        warped = dict(class_names=CLASS_NAMES, coordinate_space="warped_xyxy", records=records,
                      dataset_hash=digest(records), split_hash=digest(sorted((r["id"], r["split"]) for r in records)))
        aligned = deepcopy(warped)
        aligned["coordinate_space"] = "aligned_xyxy"
        images = [dict(id=r["id"], split=r["split"], status="ok", predictions=[dict(**r["truth"][0], score=.8)]) for r in records]
        bundles = [prediction_bundle(m, "yolo", images, dict(model="yolo11s.pt", minimum_score=.05)) for m in (warped, aligned)]
        totals, routed, per_image = dashboard.gallery.system.evaluate_system(warped, aligned, *bundles, alignment_source="manifest")
        inputs, sources = {}, {}
        for name, manifest, bundle in zip(("warped", "aligned"), (warped, aligned), bundles):
            mp, bp = root / f"{name}_manifest.json", root / f"{name}_predictions.json"
            write_json(mp, manifest)
            write_json(bp, bundle)
            inputs[name] = dict(manifest=str(mp))
            sources[name] = dict(path=str(bp), sha256=file_hash(bp))
        run = root / "outputs/yolo_resplit_experiment/system_20261123_150000_000000"
        run.mkdir(parents=True)
        write_json(run / "summary.json", dict(confidence=.6, inputs=inputs, sources=sources,
                   dataset_hashes=dict(warped=warped["dataset_hash"], aligned=aligned["dataset_hash"]), results=totals))
        write_json(run / "routed_predictions.json", dict(images=routed))
        write_json(run / "per_image.json", per_image)

    def app(self, root):
        project = Path(__file__).resolve().parents[1]
        source = f"import sys\nfrom pathlib import Path\nsys.path.insert(0, {str(project)!r})\nimport streamlit_app as app\napp.PROJECT_ROOT=Path({str(root)!r})\napp.main()\n"
        return AppTest.from_string(source, default_timeout=60).run()

    def test_yolo_view_filters_and_no_model_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            app = self.app(root)
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertFalse(app.warning)
            self.assertFalse(app.radio)
            self.assertEqual([m.value for m in app.metric], ["1.0000", "1.0000", "1.0000", "2", "2"])
            next(s for s in app.selectbox if s.label == "사용 모델").set_value("예비 모델").run()
            self.assertEqual(app.metric[4].value, "1")
            next(t for t in app.text_input if t.label == "검사 ID 검색").set_value("missing").run()
            self.assertEqual(app.metric[4].value, "0")
            self.assertFalse(app.exception)
            next(t for t in app.text_input if t.label == "검사 ID 검색").set_value("").run()
            next(s for s in app.selectbox if s.label == "사용 모델").set_value("전체").run()
            next(s for s in app.selectbox if s.label == "데이터 범위").set_value("val").run()
            self.assertEqual(app.metric[3].value, "1")
            next(s for s in app.selectbox if s.label == "평가 IoU").set_value("0.5").run()
            self.assertFalse(app.exception)

    def test_no_saved_yolo_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self.app(Path(tmp))
            self.assertFalse(app.exception)
            self.assertTrue(app.info)
            self.assertFalse(app.metric)


if __name__ == "__main__":
    unittest.main()
