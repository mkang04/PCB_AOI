import contextlib
import importlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

classifier = importlib.import_module("3-3-2_akaze_roi_classifier")


class TrainListTest(unittest.TestCase):
    def error_after_validation(self, ids, expected_ids):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_list = root / "train_ids.txt"
            train_list.write_text("\n".join(ids), encoding="utf-8")
            manifest = dict(coordinate_space="warped_xyxy", records=[dict(id=key, split="train") for key in expected_ids])
            argv = ["classifier", "--candidates", str(root), "--train-list", str(train_list),
                    "--out", str(root / "model.yml")]
            error = io.StringIO()
            with patch.object(sys, "argv", argv), patch("detection_experiment.load_manifest", return_value=manifest), \
                    contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as caught:
                classifier.main()
            self.assertEqual(caught.exception.code, 2)
            return error.getvalue()

    def test_accepts_manifest_train_size_instead_of_fixed_850(self):
        for count in (2, 850, 1045):
            with self.subTest(count=count):
                ids = [str(i) for i in range(count)]
                # 빈 후보 폴더라 실제 학습 직전의 클래스 부족 검사에서 멈춰야 한다.
                self.assertIn("학습 후보에 없는 종류", self.error_after_validation(ids, ids))

    def test_rejects_duplicate_empty_and_different_ids(self):
        self.assertIn("중복 없는", self.error_after_validation(["a", "a"], ["a"]))
        self.assertIn("1개 이상", self.error_after_validation([], []))
        self.assertIn("train ID가 다릅니다", self.error_after_validation(["a"], ["b"]))


if __name__ == "__main__":
    unittest.main()
