"""실행 명령 python tools/check_detector_comparison.py. GPU 없이 공통 비교 회귀 검사."""

from copy import deepcopy
import importlib
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from detection_experiment import (CLASS_NAMES, digest, file_hash, load_manifest, prediction_bundle,
    read_json, read_yolo, save_predictions, transform_box, validate_predictions,
    verify_compatible_manifest, write_json)

comparison = importlib.import_module("6-3_compare_detectors")
training = importlib.import_module("6-2_train_rfdetr")


def rejects(function, *args):
    try:
        function(*args)
    except (ValueError, KeyError):
        return
    raise AssertionError("잘못된 입력을 허용했습니다")


def fixture(root):
    (root / "data.yaml").write_text("train: train/images\nval: val/images\ntest: test/images\n", encoding="utf-8")
    records = []
    for index, split in enumerate(("train", "val", "val", "test", "test")):
        image_id = str(index)
        image_path = f"{image_id}.png"
        label_path = f"{image_id}.txt"
        Image.new("RGB", (64, 64), "white").save(root / image_path)
        (root / label_path).write_text("0 .3125 .3125 .3125 .3125\n", encoding="utf-8")
        records.append(dict(id=image_id, split=split, image=image_path, label=label_path,
            width=64, height=64, H=np.eye(3).tolist(), image_sha256=file_hash(root / image_path),
            label_sha256=file_hash(root / label_path), truth=read_yolo(root / label_path, 64, 64)))
    manifest = dict(class_names=CLASS_NAMES, coordinate_space="warped_xyxy", records=records,
                    data_yaml_sha256=file_hash(root / "data.yaml"),
                    split_hash=digest(sorted((r["id"], r["split"]) for r in records)), dataset_hash=digest(records))
    write_json(root / "manifest.json", manifest)
    return manifest


def check_geometry():
    box = [10, 20, 30, 40]
    assert transform_box(box, np.eye(3), 100, 100) == box
    assert transform_box(box, [[1, 0, 5], [0, 1, -10], [0, 0, 1]], 100, 100) == [15, 10, 35, 30]
    assert transform_box(box, [[0, -1, 100], [1, 0, 0], [0, 0, 1]], 100, 100) == [60, 10, 80, 30]
    assert transform_box(box, [[1, 0, -20], [0, 1, 0], [0, 0, 1]], 100, 100) == [0, 20, 10, 40]
    assert transform_box(box, [[1, 0, 100], [0, 1, 0], [0, 0, 1]], 100, 100) is None
    rejects(transform_box, box, np.zeros((3, 3)), 100, 100)
    rejects(transform_box, box, [[1, 0, 0], [0, 1, 0], [.1, 0, -2]], 100, 100)
    truth = [dict(bbox=box, class_id=0)]
    wrong = comparison.evaluate_image([dict(bbox=box, class_id=1)], truth, .3)
    assert wrong["location"]["tp"] == 1
    assert wrong["classification"]["tp"] == 0 and wrong["classification"]["fp"] == wrong["classification"]["fn"] == 1
    duplicate = comparison.evaluate_image(truth*2, truth, .3)
    assert duplicate["classification"]["tp"] == 1 and duplicate["classification"]["fp"] == 1
    failed = comparison.evaluate_image([], truth, .3)
    assert failed["classification"]["fn"] == 1 and failed["classification"]["f1"] == 0


def check_results(root):
    manifest = fixture(root)
    assert load_manifest(root) == manifest
    images = []
    for record in manifest["records"][1:]:
        images.append(dict(id=record["id"], split=record["split"], status="ok", time_ms=1, error=None,
            predictions=[dict(**record["truth"][0], score=.8)]))
    bundle = prediction_bundle(manifest, "rfdetr", images, dict(hardware={}, minimum_score=.05))
    validate_predictions(bundle, manifest)
    threshold, trials = comparison.choose_threshold(bundle, manifest["records"])
    assert threshold == .05 and len(trials) == 19
    broken = deepcopy(bundle)
    broken["images"][0]["predictions"][0]["class_id"] = 6
    rejects(validate_predictions, broken, manifest)
    broken = deepcopy(bundle)
    broken["images"][0]["predictions"][0]["score"] = float("nan")
    rejects(validate_predictions, broken, manifest)
    broken = deepcopy(bundle)
    broken["images"][0]["status"] = "failed"
    rejects(validate_predictions, broken, manifest)
    broken = deepcopy(bundle)
    broken["images"][0]["id"] = broken["images"][1]["id"]
    rejects(validate_predictions, broken, manifest)
    (root / "rfdetr").mkdir()
    bundle["images"][-1].update(status="failed", predictions=[], time_ms=None, error="mock failure")
    save_predictions(root / "rfdetr", bundle, manifest)
    assert read_json(root / "rfdetr/predictions.json") == bundle
    rf = prediction_bundle(manifest, "rf", images=deepcopy(images), provenance={})
    rf["images"][-1].update(status="ok", predictions=[dict(**manifest["records"][-1]["truth"][0], score=None)], time_ms=2)
    (root / "rf").mkdir()
    save_predictions(root / "rf", rf, manifest)
    output = comparison.compare(root, [root / "rf/predictions.json", root / "rfdetr/predictions.json"], root / "comparison")
    report = read_json(output / "comparison.json")
    counts = report["methods"]["rfdetr"]["test_all"]["0.3"]["classification"]
    assert (counts["tp"], counts["fp"], counts["fn"]) == (1, 0, 1)
    assert len(report["common_success_ids"]) == 1
    assert "data:image/png;base64," in (output / "report.html").read_text(encoding="utf-8")
    (root / "1.txt").write_text("", encoding="utf-8")
    assert read_yolo(root / "1.txt", 64, 64) == []
    rejects(load_manifest, root)
    return output


def check_oom(root):
    run = root / "training"
    run.mkdir()
    calls = []
    class Model:
        def train(self, **kwargs):
            calls.append(kwargs)
            folder = Path(kwargs["output_dir"])
            if kwargs["batch_size"] == 4:
                (folder / "last.ckpt").write_text("mock full checkpoint")
                raise RuntimeError("CUDA out of memory")
            (folder / "checkpoint_best_total.pth").write_text("mock weights")
    attempt = training.train_attempts(run, root, 100, Model, lambda: None)
    assert attempt.name.endswith("batch2")
    assert calls[1]["resume"].endswith("last.ckpt")
    assert calls[1]["batch_size"]*calls[1]["grad_accum_steps"] == 16
    assert calls[1]["run_test"] is False and calls[1]["seed"] == 42
    assert read_json(run / "attempts.json")[-1]["status"] == "complete"
    resumed = root / "resumed"
    resumed.mkdir()
    training.train_attempts(resumed, root, 100, Model, lambda: None, attempt / "last.ckpt")
    assert calls[2]["resume"].endswith("last.ckpt")


def check_dashboard(root, output):
    from streamlit.testing.v1 import AppTest
    from detection_experiment import ROOT

    target = root / "outputs/detector_comparison"
    target.mkdir(parents=True)
    import shutil
    shutil.copytree(output, target / output.name)
    source = f"import sys\nfrom pathlib import Path\nsys.path.insert(0, {str(ROOT)!r})\nimport streamlit_app as app\napp.PROJECT_ROOT=Path({str(root)!r})\napp.main()\n"
    app = AppTest.from_string(source, default_timeout=30).run()
    assert not app.exception, [e.message for e in app.exception]
    app.radio[0].set_value("모델 비교").run()
    assert not app.exception, [e.message for e in app.exception]
    assert len(app.dataframe) == 2 and len(app.selectbox) == 2


def check_predict_background(root):
    from types import SimpleNamespace
    from unittest.mock import patch
    import sys

    dataset = root / "predict_test"
    dataset.mkdir()
    manifest = fixture(dataset)
    run = dataset / "model"
    run.mkdir()
    weights = run / "best.pth"
    weights.write_bytes(b"mock weights")
    write_json(run / "summary.json", dict(dataset_hash=manifest["dataset_hash"], epochs=100,
        best_checkpoint="best.pth", best_sha256=file_hash(weights)))
    class Model:
        class_names = CLASS_NAMES

        def predict(self, image, threshold):
            return SimpleNamespace(xyxy=np.array([[10, 10, 30, 30], [1, 1, 5, 5]]),
                class_id=np.array([0, 6]), confidence=np.array([.8, .9]))

    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    rfdetr = SimpleNamespace(RFDETR=SimpleNamespace(from_checkpoint=lambda *args, **kwargs: Model()))
    args = SimpleNamespace(dataset=dataset, run=run, runs=dataset / "runs")
    with patch.dict(sys.modules, torch=torch, rfdetr=rfdetr), patch.object(training, "version", return_value="1.12.1"):
        training.predict(args)
    output = next(args.runs.glob("predictions_*/predictions.json"))
    bundle = read_json(output)
    validate_predictions(bundle, manifest)
    assert len(bundle["images"]) == 4
    assert all(r["status"] == "ok" and len(r["predictions"]) == 1 and
               r["predictions"][0]["class_id"] == 0 for r in bundle["images"])


def check_curves(root):
    from unittest.mock import patch
    import matplotlib.pyplot as plt

    attempt = root / "curves"
    attempt.mkdir()
    (attempt / "metrics.csv").write_text(
        "epoch,train/loss,val/mAP_50_95\n0,2.0,\n0,,0.5\n1,0,\n1,,0.7\n", encoding="utf-8")
    with patch.object(plt, "close"):
        training.save_curves(attempt)
        figure = plt.gcf()
        assert len(figure.axes[0].lines) == len(figure.axes[1].lines) == 1
        assert list(figure.axes[0].lines[0].get_ydata()) == [2.0, 0.0]
        assert list(figure.axes[1].lines[0].get_ydata()) == [.5, .7]
        assert (attempt / "learning_curves.png").stat().st_size > 0
    plt.close(figure)


def check_manifest_line_endings(root):
    import hashlib

    dataset = root / "line_endings"
    dataset.mkdir()
    manifest = fixture(dataset)
    other = deepcopy(manifest)
    for record in other["records"]:
        raw = (dataset / record["label"]).read_bytes().replace(b"\r\n", b"\n")
        record["label_sha256"] = hashlib.sha256(raw).hexdigest()
    other["dataset_hash"] = digest(other["records"])
    verify_compatible_manifest(dataset, manifest, other)
    windows = deepcopy(other)
    for record in windows["records"]:
        raw = (dataset / record["label"]).read_bytes().replace(b"\r\n", b"\n")
        record["label_sha256"] = hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest()
    windows["dataset_hash"] = digest(windows["records"])
    verify_compatible_manifest(dataset, manifest, windows)
    broken = deepcopy(other)
    broken["records"][0]["label_sha256"] = "0" * 64
    broken["dataset_hash"] = digest(broken["records"])
    rejects(verify_compatible_manifest, dataset, manifest, broken)
    broken = deepcopy(other)
    broken["records"][0]["truth"][0]["bbox"][0] += 1
    broken["dataset_hash"] = digest(broken["records"])
    rejects(verify_compatible_manifest, dataset, manifest, broken)
    broken = deepcopy(other)
    broken["records"][0]["image_sha256"] = "0" * 64
    broken["dataset_hash"] = digest(broken["records"])
    rejects(verify_compatible_manifest, dataset, manifest, broken)


def main():
    check_geometry()
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        output = check_results(root)
        check_oom(root)
        check_predict_background(root)
        check_curves(root)
        check_manifest_line_endings(root)
        check_dashboard(root, output)
    print("좌표 변환·클래스·중복·실패 FN·임계값·보고서·OOM 재개 검사 통과")


if __name__ == "__main__":
    main()
