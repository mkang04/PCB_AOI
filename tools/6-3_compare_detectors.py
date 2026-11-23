"""RF 재학습, 검출 결과 공통 평가 및 HTML 보고서.

python tools/6-3_compare_detectors.py rf
python tools/6-3_compare_detectors.py compare --predictions RF/predictions.json RFDETR/predictions.json
"""

import argparse
import base64
import csv
from html import escape
import importlib
from pathlib import Path
import statistics
import subprocess
import sys

from PIL import Image
import numpy as np

from detection_experiment import (CLASS_NAMES, DATASET, ROOT, file_hash, hardware, load_manifest,
    prediction_bundle, read_json, save_predictions, transform_box, validate_predictions,
    verify_compatible_manifest, validate_rf_input, rf_registration, write_json)
from run_paths import create_run_directory, latest_run

evaluation = importlib.import_module("3-3_akaze_defect_candidates")
draw_boxes = importlib.import_module("4-0_deeppcb_to_yolo").draw_boxes


def evaluate_image(predictions, truth, iou):
    spatial = evaluation.evaluate_boxes([p["bbox"] for p in predictions], [g["bbox"] for g in truth], iou)
    typed = evaluation.evaluate_types([dict(bbox=p["bbox"], class_id=p["class_id"]+1) for p in predictions],
                                      [[*g["bbox"], g["class_id"]+1] for g in truth], iou)
    return dict(location=spatial, classification=typed)


def aggregate(rows):
    result = {}
    for kind in ("location", "classification"):
        result[kind] = evaluation.metrics(*(sum(r[kind][k] for r in rows) for k in ("tp", "fp", "fn")))
    result["per_class"] = []
    for index, name in enumerate(CLASS_NAMES):
        metrics = evaluation.metrics(*(sum(r["classification"]["per_class"][index][k] for r in rows) for k in ("tp", "fp", "fn")))
        result["per_class"].append(dict(class_id=index, class_name=name, **metrics))
    return result


def selected_predictions(image, threshold):
    return [p for p in image["predictions"] if threshold is None or p["score"] >= threshold]


def choose_threshold(bundle, records):
    if bundle["method"] == "rf":
        return None, []
    lookup = {r["id"]: r for r in records if r["split"] == "val"}
    trials = []
    for step in range(1, 20):
        threshold = step / 20
        rows = [evaluate_image(selected_predictions(image, threshold), lookup[image["id"]]["truth"], .3)
                for image in bundle["images"] if image["split"] == "val"]
        trials.append(dict(threshold=threshold, **aggregate(rows)["classification"]))
    # 오름차순 순회하므로 동률이면 낮은 임계값을 유지한다.
    best = max(trials, key=lambda r: r["f1"] or 0)
    return best["threshold"], trials


def rf_bundle(manifest, sources, model):
    if manifest["coordinate_space"] != "warped_xyxy":
        raise ValueError("RF 공통 평가는 warped 좌표의 정답이 필요합니다")
    metadata = read_json(model.with_suffix(".json"))
    train_ids = {r["id"] for r in manifest["records"] if r["split"] == "train"}
    if metadata["training_split"] != "train" or set(metadata["requested_training_ids"]) != train_ids:
        raise ValueError("RF 모델을 manifest와 같은 train ID로 다시 학습하세요")
    if not set(metadata["training_ids"]) <= train_ids:
        raise ValueError("RF 학습 ID에 val/test가 포함됐습니다")
    if metadata["dataset_hash"] != manifest["dataset_hash"] or metadata["split_hash"] != manifest["split_hash"]:
        raise ValueError("RF 학습 데이터셋 해시가 다릅니다")
    candidates, diagnoses = {}, {}
    for source in sources:
        summary = read_json(source / "summary.json")
        for row in summary["records"]:
            if row["id"] in candidates:
                raise ValueError(f"RF 결과 ID 중복 {row['id']}")
            candidates[row["id"]] = (row, source)
    images = []
    for record in manifest["records"]:
        if record["split"] not in ("val", "test"):
            continue
        result = dict(id=record["id"], split=record["split"], status="failed", predictions=[],
                      time_ms=None, error="RF 처리 결과 없음")
        entry = candidates.get(record["id"])
        if entry:
            row, source = entry
            diagnosis = read_json(Path(row["diagnosis_path"]))
            validate_rf_input(diagnosis, record, require_alignment=False)
            config = diagnosis.get("config", {})
            diagnoses[config.get("run_id", str(Path(row["diagnosis_path"]).parent.parent.parent))] = config
            if row["status"] == "processed":
                detail = read_json(source / record["id"] / "candidates.json")
                diagnosis = rf_registration(diagnosis, detail)
                path = Path(detail["classification_model"])
                if file_hash(path) != file_hash(model) or detail.get("classification_model_sha256") != file_hash(model):
                    raise ValueError("RF 결과와 재학습 모델이 다릅니다")
                # 비교 입력은 모든 방법에서 warped 이미지로 통일한다.
                if detail.get("inspection_source") != "aligned":
                    result["error"] = "원본 test 우회 입력 사용. 공통 warped 입력 평가에서 실패로 집계"
                else:
                    inverse = np.linalg.inv(validate_rf_input(diagnosis, record))
                    boxes = []
                    for candidate in detail["candidates"]:
                        bbox = transform_box(candidate["bbox"], inverse, record["width"], record["height"])
                        if bbox is not None:
                            boxes.append(dict(bbox=bbox, class_id=candidate["class_id"]-1, score=None))
                    result.update(status="ok", predictions=boxes, error=None)
                    if diagnosis.get("processing_ms") is not None and detail.get("processing_ms") is not None:
                        result["time_ms"] = diagnosis["processing_ms"] + detail["processing_ms"]
            else:
                result["error"] = row.get("error", "정합 또는 후보 추출 실패")
        images.append(result)
    return prediction_bundle(manifest, "rf", images, dict(model_metadata=metadata, model_sha256=file_hash(model),
        registration_configs=diagnoses, hardware=hardware(),
        coordinate_conversion="RF aligned prediction bbox corners -> inverse of actual registration H -> warped"))


def run_rf(args):
    manifest = load_manifest(args.dataset)
    output, _ = create_run_directory(ROOT / "outputs/rf_comparison")
    tools = ROOT / "tools"
    def execute(script, *arguments):
        subprocess.run([sys.executable, str(tools / script), *map(str, arguments)], check=True)
    execute("3-3_akaze_defect_candidates.py", "--split", "trainval", "--no-classifier", "--out", output / "training_candidates")
    training = latest_run(output / "training_candidates")
    model = output / "model_train850.yml"
    execute("3-3-2_akaze_roi_classifier.py", "--candidates", training, "--train-list", args.dataset / "train_ids.txt", "--out", model)
    sources = []
    for split in ("trainval", "test"):
        execute("3-3_akaze_defect_candidates.py", "--split", split, "--classifier", model, "--out", output / split)
        sources.append(latest_run(output / split))
    bundle = rf_bundle(manifest, sources, model)
    save_predictions(output, bundle, manifest)
    print(f"RF 공통 결과 저장 완료 {output / 'predictions.json'}")


def report_html(comparison, flat_rows, output):
    columns = ["method", "scope", "iou", "images", "success_rate", "threshold", "precision", "recall", "f1", "location_f1", "mean_ms"]
    header = "".join(f"<th>{escape(key)}</th>" for key in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(row.get(key)))}</td>" for key in columns) + "</tr>" for row in flat_rows)
    examples = "".join(f'<figure><img src="data:image/png;base64,{base64.b64encode((output / r["file"]).read_bytes()).decode()}" width="640"><figcaption>{escape(r["method"])} {escape(r["id"])}</figcaption></figure>' for r in comparison["examples"])
    classes = "".join(f"<tr><td>{escape(method)}</td><td>{escape(row['class_name'])}</td><td>{row['recall']}</td></tr>"
                      for method, result in comparison["methods"].items() for row in result["test_all"]["0.3"]["per_class"])
    provenance = escape(__import__("json").dumps({m: r["provenance"] for m, r in comparison["methods"].items()}, ensure_ascii=False, indent=2))
    content = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>PCB 검출 방법 비교</title>
<style>body{{font:16px sans-serif;margin:32px;color:#2b2b2b}}table{{border-collapse:collapse}}td,th{{border:1px solid #ddd;padding:8px}}img{{max-width:100%}}pre{{white-space:pre-wrap}}</style>
<h1>PCB 검출 방법 비교</h1><p>동일 warped 이미지와 split. 주 지표는 test 전체의 class-aware micro F1, IoU 0.3. 보조 지표는 IoU 0.5. 처리 실패의 모든 정답을 FN으로 집계합니다. confidence는 val에서만 선택합니다.</p>
<p>데이터셋 해시 {comparison['dataset_hash']}</p><table><tr>{header}</tr>{body}</table>
<h2>test 전체 결함 종류별 Recall, IoU 0.3</h2><table><tr><th>방법</th><th>결함 종류</th><th>Recall</th></tr>{classes}</table>
<p>처리 시간은 전처리·추론·후처리 합계이며 파일 입출력을 제외합니다. 값이 None이면 측정 기록이 없습니다. 방법별 CPU/GPU 환경을 함께 확인하세요.</p>
<h2>오류 예시</h2><p>초록색은 정답, 빨간색은 예측입니다.</p>{examples}
<h2>실험 환경과 설정</h2><pre>{provenance}</pre></html>'''
    (output / "report.html").write_text(content, encoding="utf-8")


def method_name(bundle):
    """비교 표에 쓸 방법 이름. YOLO는 버전끼리 구분하도록 가중치 파일 이름을 쓴다(yolov8s, yolo11s, yolo26s)."""
    if bundle["method"] == "yolo":
        model = bundle["provenance"].get("model")
        if not model:
            raise ValueError("YOLO 결과에 provenance.model(사전학습 가중치 이름)이 없습니다")
        return Path(model).stem
    return bundle["method"]


def compare(dataset, paths, output_base, compatible_manifests=()):
    manifest = load_manifest(dataset)
    manifests = {manifest["dataset_hash"]: manifest}
    for path in compatible_manifests:
        other = read_json(path)
        verify_compatible_manifest(dataset, manifest, other)
        manifests[other["dataset_hash"]] = other
    bundles = [read_json(path) for path in paths]
    names = [method_name(b) for b in bundles]
    if len(set(names)) != len(bundles) or len(bundles) < 2:
        raise ValueError(f"서로 다른 검출 방법의 결과를 2개 이상 지정하세요 {names}")
    for bundle in bundles:
        matching = manifests.get(bundle["dataset_hash"])
        if matching is None:
            raise ValueError("데이터셋 해시가 다릅니다. 해당 데이터의 manifest.json을 --compatible-manifests로 지정하세요")
        validate_predictions(bundle, matching)
    records = {r["id"]: r for r in manifest["records"]}
    test_ids = {key for key, r in records.items() if r["split"] == "test"}
    common = set(test_ids)
    for bundle in bundles:
        common &= {image["id"] for image in bundle["images"] if image["status"] == "ok"}
    output, started = create_run_directory(output_base)
    (output / "examples").mkdir()
    comparison = dict(schema_version=1, started_at=started, dataset_hash=manifest["dataset_hash"],
        verified_dataset_hashes=sorted(manifests),
        split_hash=manifest["split_hash"], class_names=CLASS_NAMES, common_success_ids=sorted(common), methods={}, examples=[])
    flat, image_rows = [], []
    for bundle, source, method in zip(bundles, paths, names):
        threshold, trials = choose_threshold(bundle, manifest["records"])
        filtered = {r["id"]: {**r, "predictions": selected_predictions(r, threshold)} for r in bundle["images"]}
        test = [filtered[key] for key in sorted(test_ids)]
        successes = sum(r["status"] == "ok" for r in test)
        result = dict(threshold=threshold, threshold_trials=trials, source_sha256=file_hash(source),
                      success_count=successes, success_rate=successes/len(test), provenance=bundle["provenance"])
        for scope, ids in (("test_all", test_ids), ("common_success", common)):
            result[scope] = {}
            for iou in (.3, .5):
                evaluations = []
                for key in sorted(ids):
                    counts = evaluate_image(filtered[key]["predictions"], records[key]["truth"], iou)
                    evaluations.append(counts)
                    if scope == "test_all":
                        image_rows.append(dict(method=method, id=key, iou=iou, status=filtered[key]["status"],
                            time_ms=filtered[key].get("time_ms"), error=filtered[key].get("error"), **counts))
                metrics = aggregate(evaluations)
                result[scope][str(iou)] = metrics
                timings = [filtered[key].get("time_ms") for key in ids if filtered[key]["status"] == "ok"]
                mean_ms = statistics.mean(timings) if timings and all(t is not None for t in timings) else None
                flat.append(dict(method=method, scope=scope, iou=iou, images=len(ids), success_rate=successes/len(test),
                    threshold=threshold, **metrics["classification"], location_f1=metrics["location"]["f1"], mean_ms=mean_ms))
        comparison["methods"][method] = result
        errors = [r for r in image_rows if r["method"] == method and r["iou"] == .3 and r["classification"]["fp"]+r["classification"]["fn"]]
        errors.sort(key=lambda r: (-(r["classification"]["fp"]+r["classification"]["fn"]), r["id"]))
        for row in errors[:20]:
            record = records[row["id"]]
            relative = f"examples/{method}_{row['id']}.png"
            with Image.open(dataset / record["image"]) as image:
                draw_boxes(image, record["truth"], filtered[row["id"]]["predictions"]).save(output / relative)
            comparison["examples"].append(dict(method=method, id=row["id"], file=relative,
                                              status=row["status"], fp=row["classification"]["fp"], fn=row["classification"]["fn"]))
    write_json(output / "per_image.json", image_rows)
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    report_html(comparison, flat, output)
    write_json(output / "comparison.json", comparison)
    print(f"비교 보고서 저장 완료 {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["rf", "compare", "import-rf"])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--predictions", type=Path, nargs="+")
    parser.add_argument("--compatible-manifests", type=Path, nargs="+", default=[],
                        help="라벨 줄바꿈 차이를 검증할 다른 환경의 manifest.json")
    parser.add_argument("--sources", type=Path, nargs="+")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/detector_comparison/comparison")
    args = parser.parse_args()
    if args.command == "rf":
        run_rf(args)
    elif args.command == "import-rf":
        if not args.sources or not args.model:
            parser.error("--sources 후보 결과 폴더들과 --model train850.yml이 필요합니다")
        manifest = load_manifest(args.dataset)
        bundle = rf_bundle(manifest, args.sources, args.model)
        output, _ = create_run_directory(ROOT / "outputs/rf_comparison")
        save_predictions(output, bundle, manifest)
        print(output / "predictions.json")
    else:
        paths = args.predictions
        if not paths:
            rf = sorted((ROOT / "outputs").glob("rf_comparison_*/predictions.json"))
            detr = sorted((ROOT / "outputs/rfdetr").glob("predictions_*/predictions.json"))
            if not rf or not detr:
                parser.error("먼저 rf와 RF-DETR predict를 실행하거나 --predictions로 결과 파일들을 지정하세요")
            paths = [rf[-1], detr[-1]]
        compare(args.dataset, paths, args.output, args.compatible_manifests)


if __name__ == "__main__":
    main()
