import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
import shutil
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("evaluate_system", Path(__file__).with_name("2_evaluate_system.py"))
system = importlib.util.module_from_spec(spec)
spec.loader.exec_module(system)
from detection_experiment import CLASS_NAMES, prediction_bundle, write_json


class SystemEvaluationTest(unittest.TestCase):
    def test_newlines_only_are_compatible_without_modifying_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            label = root / "label.txt"
            label.write_bytes(b"1 0.5 0.5 0.2 0.2\r\n")
            record = dict(id="one", label="label.txt", label_sha256=system.file_hash(label))
            local = dict(class_names=CLASS_NAMES, split_hash="split", coordinate_space="warped_xyxy",
                         records=[record], dataset_hash=system.digest([record]))
            remote = copy.deepcopy(local)
            remote["records"][0]["label_sha256"] = system.hashlib.sha256(label.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            expected = system.digest(remote["records"])
            converted = system.compatible_manifest(local, root, expected)
            self.assertEqual(converted["dataset_hash"], expected)
            self.assertNotEqual(local["records"][0]["label_sha256"], converted["records"][0]["label_sha256"])
            self.assertTrue(label.read_bytes().endswith(b"\r\n"))
            with self.assertRaisesRegex(ValueError, "LF/CRLF"):
                system.compatible_manifest(local, root, "different-ground-truth")

    def test_routing_transform_fallback_failure_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix = [[1, 0, 10], [0, 1, 0], [0, 0, 1]]
            records = []
            for key, split, method in (("auto", "val", "automatic"), ("manual", "test", "manual"),
                                       ("review", "test", "automatic"), ("failure", "test", "manual")):
                folder = root / key
                folder.mkdir()
                path = folder / "diagnosis.json"
                write_json(path, dict(id=key, status="review" if key == "review" else "ok",
                                     H=matrix, H_direction="warped_to_reference"))
                records.append(dict(id=key, split=split, width=100, height=100,
                    truth=[dict(bbox=[1, 1, 9, 9], class_id=1)],
                    alignment=dict(method=method, path=str(path), sha256=system.file_hash(path),
                                   H=matrix, H_direction="warped_to_reference")))
            warped = dict(coordinate_space="warped_xyxy", class_names=CLASS_NAMES,
                          dataset_hash="warped", split_hash="same", records=records)
            aligned = copy.deepcopy(warped)
            aligned.update(coordinate_space="aligned_xyxy", dataset_hash="aligned")
            warped_images, aligned_images = [], []
            for record in records:
                key = record["id"]
                box = dict(bbox=[1, 1, 9, 9], class_id=1, score=.6)
                warped_images.append(dict(id=key, split=record["split"],
                    status="failed" if key == "failure" else "ok",
                    predictions=[] if key in ("auto", "failure") else [box]))
                # 수동·review에는 엉뚱한 aligned 결과를 넣어 예비 경로 사용을 검증한다.
                aligned_images.append(dict(id=key, split=record["split"], status="ok",
                    predictions=[dict(box, bbox=[11, 1, 19, 9])] if key == "auto" else []))
            provenance = dict(model="yolo11s.pt", minimum_score=.05)
            wb = prediction_bundle(warped, "yolo", warped_images, provenance)
            ab = prediction_bundle(aligned, "yolo", aligned_images, provenance)
            ab["coordinate_space"] = "aligned_xyxy"
            originals = copy.deepcopy((warped, aligned, wb, ab))
            totals, images, rows = system.evaluate_system(warped, aligned, wb, ab)
            self.assertEqual(totals["val"]["routes"], {"aligned": 1})
            self.assertEqual(totals["test"]["routes"], {"warped": 3})
            self.assertEqual(totals["val"]["scores"]["system"]["0.3"]["classification"]["tp"], 1)
            self.assertEqual(totals["val"]["scores"]["warped_only"]["0.3"]["classification"]["fn"], 1)
            self.assertEqual(totals["test"]["scores"]["system"]["0.3"]["classification"]["fn"], 1)
            self.assertEqual(images[0]["predictions"][0]["bbox"], [1, 1, 9, 9])
            self.assertEqual((warped, aligned, wb, ab), originals)
            mismatch = copy.deepcopy(wb)
            mismatch["dataset_hash"] = "different-training-dataset"
            with self.assertRaisesRegex(ValueError, "warped-manifest"):
                system.evaluate_system(warped, aligned, mismatch, ab)
            wp, ap = root / "warped.json", root / "aligned.json"
            write_json(wp, wb)
            write_json(ap, ab)
            with patch.object(system, "load_evaluation_manifest", side_effect=[warped, aligned]), patch.object(
                system.sys, "argv", ["evaluate", "--dataset-root", str(root / "datasets"), "--warped-predictions", str(wp),
                                     "--aligned-predictions", str(ap), "--output", str(root / "system")]):
                system.main()
            output = next(root.glob("system_*"))
            for name in ("summary.json", "summary.csv", "routed_predictions.json", "per_image.json"):
                self.assertTrue((output / name).is_file())
            saved = system.read_json(output / "summary.json")
            self.assertEqual(saved["confidence"], .6)
            self.assertFalse(saved["filter"])
            self.assertEqual(saved["results"]["test"]["routes"], {"warped": 3})
            relocated = root / "relocated"
            for record in records:
                destination = relocated / Path(record["alignment"]["path"]).parent.parent.name / record["id"]
                destination.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(record["alignment"]["path"], destination / "diagnosis.json")
            self.assertEqual(system.route(records[0], relocated)[0], "aligned")
            bad = copy.deepcopy(aligned)
            bad["records"][0]["split"] = "test"
            with self.assertRaises(ValueError):
                system.evaluate_system(warped, bad, wb, ab)
            (root / "auto/diagnosis.json").unlink()
            with self.assertRaises(ValueError):
                system.evaluate_system(warped, aligned, wb, ab)
            self.assertEqual(system.route(records[0], alignment_source="manifest")[0], "aligned")
            self.assertEqual(system.route(records[1], alignment_source="manifest")[0], "warped")
            invalid = copy.deepcopy(records[0])
            invalid["alignment"]["H"] = [[0, 0, 0]] * 3
            with self.assertRaises(ValueError):
                system.route(invalid, alignment_source="manifest")


if __name__ == "__main__":
    unittest.main()
