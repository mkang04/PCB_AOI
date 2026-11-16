"""임시 폴더에서 실행별 저장과 최신 정합 자동 연결을 검증한다."""

import contextlib
from datetime import datetime, timezone
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from run_paths import create_run_directory, latest_run


def check_paths(root):
    base = root / "registration"
    base.mkdir()
    (base / "summary.json").write_text("{}", encoding="utf-8")
    assert latest_run(base) == base
    with patch("run_paths.datetime") as clock:
        clock.now.return_value = datetime(2026, 11, 16, 12, 30, tzinfo=timezone.utc)
        first, _ = create_run_directory(base)
        second, _ = create_run_directory(base)
    assert first != second
    (first / "summary.json").write_text("{}", encoding="utf-8")
    assert latest_run(base) == first
    (second / "summary.json").write_text("{}", encoding="utf-8")
    assert latest_run(base) == second
    other = root / "registration_test_99999999_235959_999999"
    other.mkdir()
    (other / "summary.json").write_text("{}", encoding="utf-8")
    assert latest_run(base) == second


def check_pipeline(root):
    registration = importlib.import_module("3-2_akaze_registration")
    extraction = importlib.import_module("3-3_akaze_defect_candidates")
    selection = registration.PROJECT_ROOT / "outputs/akaze_inspection/comparison/best.json"
    output = root / "outputs/akaze_inspection"
    with patch.object(registration, "PROJECT_ROOT", root), patch.object(extraction, "ROOT", root):
        argv = ["registration", "--selection", str(selection), "--split", "test", "--limit", "1"]
        with patch.object(sys, "argv", argv):
            registration.main()
        first = latest_run(output / "registration_test")
        original = (first / "summary.json").read_bytes()
        (first / "manual_reviews.csv").write_text("status,id,judgment\n", encoding="utf-8")
        with patch.object(sys, "argv", argv):
            registration.main()
        second = latest_run(output / "registration_test")
        assert first != second and (first / "summary.json").read_bytes() == original
        assert (first / "manual_reviews.csv").exists() and not (second / "manual_reviews.csv").exists()
        assert json.loads(original)["config"]["run_started_at"].endswith("+09:00")
        argv = ["extraction", "--split", "test", "--no-classifier", "--limit", "1"]
        with patch.object(sys, "argv", argv):
            extraction.main()
        first_defects = latest_run(output / "defects_test")
        original_defects = (first_defects / "summary.json").read_bytes()
        with patch.object(sys, "argv", argv):
            extraction.main()
        second_defects = latest_run(output / "defects_test")
        summary = json.loads((second_defects / "summary.json").read_text(encoding="utf-8"))
        assert first_defects != second_defects
        assert (first_defects / "summary.json").read_bytes() == original_defects
        assert Path(summary["options"]["aligned"]) == second
        assert summary["processed"] == 1 and (second_defects / "evaluation.json").is_file()
        assert len(list(output.glob("registration_test_*/summary.json"))) == 2
        assert len(list(output.glob("defects_test_*/summary.json"))) == 2


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
        root = Path(temporary)
        check_paths(root)
        check_pipeline(root)
    print("실행별 저장·기존 결과 보존·최신 완료 정합 연결 검증 통과")
