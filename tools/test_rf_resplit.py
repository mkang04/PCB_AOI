import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

import numpy as np
from PIL import Image

from detection_experiment import file_hash, read_json, rf_registration, validate_rf_input, write_json

classifier = importlib.import_module("3-3-2_akaze_roi_classifier")
comparison = importlib.import_module("6-3_compare_detectors")


class RFResplitTest(unittest.TestCase):
    def test_manual_alignment_overrides_failed_automatic_record(self):
        extraction = importlib.import_module("3-3_akaze_defect_candidates")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "input.png"
            Image.new("L", (32, 32), "white").save(image)
            automatic = dict(id="manual", status="failed", H=None, moving_path=str(image),
                             reference_path=str(image), config=dict(local_grid=4))
            matrix = [[1, 0, 2], [0, 1, 0], [0, 0, 1]]
            manual = dict(id="manual", method="manual_rigid", H=matrix, H_direction="warped_to_reference")
            write_json(root / "manual_alignment.json", manual)
            working = dict(automatic)
            _, aligned, valid, _, source = extraction.load_defect_inputs(working, root)
            self.assertEqual(working["H"], matrix)
            self.assertEqual(source, "aligned")
            self.assertEqual(aligned.shape, (32, 32))
            self.assertTrue(np.all(valid[:, :2] == 0))
            detail = dict(registration_H=working["H"], registration_H_direction=working["H_direction"],
                          registration_method="manual")
            restored = rf_registration(automatic, detail)
            self.assertEqual(restored["H"], matrix)
            self.assertEqual(restored["config"]["local_grid"], 0)
            self.assertIsNone(automatic["H"])
            write_json(root / "manual_alignment.json", dict(manual, id="wrong"))
            with self.assertRaises(ValueError):
                extraction.load_defect_inputs(dict(automatic), root)

    def test_training_uses_manifest_labels_in_actual_aligned_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "input.png"
            Image.new("L", (100, 100), "white").save(image)
            matrix = [[1, 0, 10], [0, 1, 0], [0, 0, 1]]
            truth = [dict(bbox=[5, i*12+1, 15, i*12+9], class_id=i) for i in range(6)]
            record = dict(id="train", split="train", width=100, height=100, truth=truth,
                          image_sha256=file_hash(image), H=np.eye(3).tolist())
            manifest = dict(coordinate_space="warped_xyxy", records=[record], dataset_hash="hash", split_hash="split")
            diagnosis = root / "diagnosis.json"
            write_json(diagnosis, dict(id="train", H=matrix, H_direction="warped_to_reference",
                moving_path=str(image), reference_path=str(image), config=dict(reference="temp", local_grid=0)))
            folder = root / "train"
            folder.mkdir()
            write_json(folder / "candidates.json", dict(id="train", diagnosis_path=str(diagnosis),
                inspection_source="aligned", inspection_image_path=str(image), candidates=[
                    dict(bbox=[15, i*12+1, 25, i*12+9]) for i in range(6)]))
            write_json(root / "summary.json", dict(options={}))
            train_list = root / "train_ids.txt"
            train_list.write_text("train\n", encoding="utf-8")
            class Model:
                def setMaxDepth(self, *args): pass
                def setMinSampleCount(self, *args): pass
                def setTermCriteria(self, *args): pass
                def train(self, samples, layout, targets):
                    np.testing.assert_array_equal(targets, np.arange(1, 7))
                    return True
                def save(self, path): Path(path).write_bytes(b"model")
            with patch.object(sys, "argv", ["rf", "--candidates", str(root), "--train-list", str(train_list),
                    "--out", str(root / "model.yml")]), patch("detection_experiment.load_manifest", return_value=manifest), \
                    patch.object(classifier.cv2.ml, "RTrees_create", return_value=Model()):
                classifier.main()
            self.assertEqual(read_json(root / "model.json")["training_ids"], ["train"])
            bad = dict(record, image_sha256="wrong")
            with self.assertRaises(ValueError): validate_rf_input(read_json(diagnosis), bad)
            bad_diagnosis = dict(read_json(diagnosis), config=dict(local_grid=4))
            with self.assertRaises(ValueError): validate_rf_input(bad_diagnosis, record)

    def test_evaluation_uses_actual_inverse_and_keeps_failed_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "input.png"
            image.write_bytes(b"same warped input")
            model = root / "model.yml"
            model.write_bytes(b"RF")
            write_json(model.with_suffix(".json"), dict(training_split="train", requested_training_ids=["train"],
                       training_ids=["train"], dataset_hash="hash", split_hash="split"))
            records, rows = [dict(id="train", split="train")], []
            for split in ("val", "test"):
                records.append(dict(id=split, split=split, width=100, height=100, H=np.eye(3).tolist(),
                                    image_sha256=file_hash(image)))
                folder = root / split
                folder.mkdir()
                diagnosis = folder / "diagnosis.json"
                write_json(diagnosis, dict(id=split, moving_path=str(image), H_direction="warped_to_reference",
                    H=[[1, 0, 10], [0, 1, 0], [0, 0, 1]] if split == "val" else None, config=dict(local_grid=0)))
                rows.append(dict(id=split, diagnosis_path=str(diagnosis), status="processed" if split == "val" else "skipped"))
                write_json(folder / "candidates.json", dict(classification_model=str(model),
                    classification_model_sha256=file_hash(model), inspection_source="aligned",
                    candidates=[dict(bbox=[11, 1, 19, 9], class_id=1)]))
            write_json(root / "summary.json", dict(records=rows))
            manifest = dict(coordinate_space="warped_xyxy", records=records, dataset_hash="hash", split_hash="split")
            bundle = comparison.rf_bundle(manifest, [root], model)
            self.assertEqual(bundle["images"][0]["predictions"][0]["bbox"], [1, 1, 9, 9])
            self.assertEqual(bundle["images"][1]["status"], "failed")
            self.assertEqual(bundle["images"][1]["predictions"], [])


if __name__ == "__main__":
    unittest.main()
