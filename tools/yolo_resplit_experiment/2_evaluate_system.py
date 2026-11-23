"""docs/6-5 5절 재실행: 자동 정합 성공은 aligned, 나머지는 warped 예측으로 평가.

저장된 predictions.json을 재사용하며 재학습·재추론·GUI 변경은 하지 않습니다.
confidence는 val에서 이미 선택한 0.6, 차이 필터는 사용하지 않습니다.
"""

import argparse
from collections import Counter
import csv
import copy
import hashlib
import importlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detection_experiment import (CLASS_NAMES, ROOT, digest, file_hash, read_json, transform_box,
                                  validate_predictions, verify_compatible_manifest, write_json)
from run_paths import create_run_directory

evaluation = importlib.import_module("6-3_compare_detectors")
CONFIDENCE = .6


def load_evaluation_manifest(path):
    manifest = read_json(path)
    records = manifest["records"]
    if manifest["class_names"] != CLASS_NAMES or manifest["coordinate_space"] not in ("warped_xyxy", "aligned_xyxy"):
        raise ValueError(f"클래스 또는 좌표계 오류: {path}")
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)) or any(r["split"] not in ("train", "val", "test") for r in records):
        raise ValueError(f"중복 ID 또는 split 오류: {path}")
    if digest(records) != manifest["dataset_hash"] or digest(sorted((r["id"], r["split"]) for r in records)) != manifest["split_hash"]:
        raise ValueError(f"manifest 무결성 오류: {path}")
    return manifest


def compatible_manifest(manifest, dataset, expected_hash):
    """원본을 수정하지 않고 라벨 LF/CRLF 차이만 검증해 학습 manifest 해시를 재현한다."""
    if manifest["dataset_hash"] == expected_hash:
        return manifest
    candidates = [copy.deepcopy(manifest), copy.deepcopy(manifest)]
    for index, record in enumerate(manifest["records"]):
        data = (Path(dataset) / record["label"]).read_bytes().replace(b"\r\n", b"\n")
        for candidate, contents in zip(candidates, (data, data.replace(b"\n", b"\r\n"))):
            candidate["records"][index]["label_sha256"] = hashlib.sha256(contents).hexdigest()
    for candidate in candidates:
        candidate["dataset_hash"] = digest(candidate["records"])
        if candidate["dataset_hash"] == expected_hash:
            verify_compatible_manifest(dataset, manifest, candidate)
            return candidate
    raise ValueError("라벨 LF/CRLF 변환만으로 학습 dataset_hash가 재현되지 않습니다. "
                     f"로컬={manifest['dataset_hash']}, 학습={expected_hash}. "
                     "정답·H·정합 메타데이터 등 추가 차이가 있으므로 학습 당시 manifest가 필요합니다.")


def check_pair(warped, aligned):
    if warped["coordinate_space"] != "warped_xyxy" or aligned["coordinate_space"] != "aligned_xyxy":
        raise ValueError("warped / aligned 데이터셋의 좌표계를 확인하세요")
    if warped["split_hash"] != aligned["split_hash"]:
        raise ValueError("두 데이터셋의 split_hash가 다릅니다")
    left = {r["id"]: r for r in warped["records"]}
    right = {r["id"]: r for r in aligned["records"]}
    if left.keys() != right.keys():
        raise ValueError("두 데이터셋의 ID가 다릅니다")
    for key, record in left.items():
        other = right[key]
        for field in ("split", "width", "height", "alignment"):
            if record[field] != other[field]:
                raise ValueError(f"두 데이터셋의 {field}가 다릅니다: {key}")
    return left


def route(record, alignment_root=None, alignment_source="diagnosis"):
    """데이터셋 생성 때 수동 보정한 영상은 자동 H의 상태와 무관하게 예비로 보낸다."""
    alignment = record["alignment"]
    if alignment["method"] == "manual":
        return "warped", None, "manual_alignment"
    if alignment["method"] != "automatic":
        raise ValueError(f"알 수 없는 정합 방식: {record['id']}")
    if alignment_source == "manifest":
        # 학습 manifest에 저장된 배정/H를 재현하는 모드이며 자동 정합을 재실행하지 않는다.
        matrix = np.asarray(alignment["H"], dtype=float)
        if alignment.get("H_direction") != "warped_to_reference" or matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
            raise ValueError(f"학습 manifest의 자동 H가 유효하지 않습니다: {record['id']}")
        return "aligned", np.linalg.inv(matrix), "manifest_automatic"
    path = Path(alignment["path"].replace("\\", "/"))
    if alignment_root is not None:
        path = Path(alignment_root) / path.parent.parent.name / record["id"] / "diagnosis.json"
    # 기록 누락을 정합 실패로 간주하면 배정 수와 점수가 조용히 바뀌므로 중단한다.
    if path.name != "diagnosis.json" or not path.is_file():
        raise ValueError(f"자동 diagnosis.json 원본이 필요합니다: {path}")
    if file_hash(path) != alignment["sha256"]:
        raise ValueError(f"데이터셋 생성 후 자동 정합 기록이 변경됐습니다: {path}")
    diagnosis = read_json(path)
    if diagnosis["id"] != record["id"] or diagnosis.get("H_direction") != "warped_to_reference":
        raise ValueError(f"자동 정합의 ID 또는 H 방향 오류: {path}")
    if diagnosis.get("status") != "ok":
        return "warped", None, "automatic_not_ok"
    matrix = np.asarray(diagnosis.get("H"), dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
        return "warped", None, "invalid_automatic_H"
    if alignment.get("H_direction") != "warped_to_reference" or not np.allclose(matrix, alignment["H"]):
        raise ValueError(f"데이터 생성 시 사용한 H와 자동 H가 다릅니다: {record['id']}")
    return "aligned", np.linalg.inv(matrix), "automatic_ok"


def evaluate_system(warped, aligned, warped_bundle, aligned_bundle, alignment_root=None, alignment_source="diagnosis"):
    records = check_pair(warped, aligned)
    for bundle, manifest in ((warped_bundle, warped), (aligned_bundle, aligned)):
        if bundle.get("method") != "yolo" or Path(bundle.get("provenance", {}).get("model", "")).name != "yolo11s.pt":
            raise ValueError("두 입력은 YOLO11s predictions.json이어야 합니다")
        if bundle["dataset_hash"] != manifest["dataset_hash"]:
            raise ValueError(f"{manifest['coordinate_space']}: 학습 데이터 버전이 다릅니다. "
                             f"예측={bundle['dataset_hash']}, manifest={manifest['dataset_hash']}. "
                             "학습 당시의 manifest.json을 --warped-manifest / --aligned-manifest로 지정하세요. "
                             "split_hash가 같아도 정답·H가 같다는 보장은 없습니다.")
        validate_predictions(bundle, manifest)
    predictions = {"warped": {r["id"]: r for r in warped_bundle["images"]},
                   "aligned": {r["id"]: r for r in aligned_bundle["images"]}}
    images = []
    rows = []
    totals = {}
    for split in ("val", "test"):
        selected_records = [r for r in records.values() if r["split"] == split]
        if not selected_records:
            raise ValueError(f"{split} 데이터가 없습니다")
        aggregate_rows = {(method, iou): [] for method in ("system", "warped_only") for iou in (.3, .5)}
        counts = Counter()
        for record in selected_records:
            key = record["id"]
            model, inverse, reason = route(record, alignment_root, alignment_source)
            counts[model] += 1
            source = predictions[model][key]
            boxes = []
            clipped = 0
            for prediction in source["predictions"]:
                if prediction["score"] < CONFIDENCE:
                    continue
                bbox = prediction["bbox"] if inverse is None else transform_box(
                    prediction["bbox"], inverse, record["width"], record["height"])
                if bbox is None:
                    clipped += 1
                else:
                    boxes.append({**prediction, "bbox": bbox})
            baseline = [p for p in predictions["warped"][key]["predictions"] if p["score"] >= CONFIDENCE]
            images.append(dict(id=key, split=split, model=model, reason=reason, status=source["status"],
                               error=source.get("error"), clipped_boxes=clipped, predictions=boxes))
            for method, selected in (("system", boxes), ("warped_only", baseline)):
                for iou in (.3, .5):
                    score = evaluation.evaluate_image(selected, record["truth"], iou)
                    aggregate_rows[method, iou].append(score)
                    rows.append(dict(id=key, split=split, method=method, iou=iou,
                                     model=model if method == "system" else "warped",
                                     status=source["status"] if method == "system" else predictions["warped"][key]["status"],
                                     **score["classification"]))
        totals[split] = dict(images=len(selected_records), routes=dict(counts), scores={})
        for (method, iou), scores in aggregate_rows.items():
            totals[split]["scores"].setdefault(method, {})[str(iou)] = evaluation.aggregate(scores)
    return totals, images, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset/DeepPCB-resplit")
    parser.add_argument("--warped-manifest", type=Path, help="학습에 사용한 warped_inverse_H/manifest.json")
    parser.add_argument("--aligned-manifest", type=Path, help="학습에 사용한 aligned_H/manifest.json")
    parser.add_argument("--alignment-root", type=Path, help="자동 diagnosis.json 원본이 있는 registration 실행 폴더 (경로 이동 시)")
    parser.add_argument("--alignment-source", choices=("diagnosis", "manifest"), default="diagnosis",
                        help="manifest: 학습 당시 저장된 정합 방식/H로 오프라인 재현; diagnosis: 원본 자동 진단도 검증")
    parser.add_argument("--warped-predictions", type=Path, required=True)
    parser.add_argument("--aligned-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/yolo_resplit_experiment/system")
    args = parser.parse_args()
    manifest_paths = [args.warped_manifest or args.dataset_root / "warped_inverse_H/manifest.json",
                      args.aligned_manifest or args.dataset_root / "aligned_H/manifest.json"]
    if args.alignment_source == "manifest" and args.alignment_root:
        parser.error("--alignment-root는 diagnosis 모드에서만 사용합니다")
    # 재추론하지 않으므로 이미지 대신 해시로 검증된 manifest의 정답을 사용한다.
    warped, aligned = [load_evaluation_manifest(path) for path in manifest_paths]
    bundles = [read_json(p) for p in (args.warped_predictions, args.aligned_predictions)]
    output, started = create_run_directory(args.output)
    inputs = {name: dict(manifest=str(path.resolve()), manifest_sha256=file_hash(path) if path.is_file() else None,
                        manifest_dataset_hash=manifest["dataset_hash"], prediction_dataset_hash=bundle["dataset_hash"],
                        hash_match=manifest["dataset_hash"] == bundle["dataset_hash"],
                        manifest_split_hash=manifest["split_hash"], prediction_split_hash=bundle["split_hash"],
                        coordinate_space=manifest["coordinate_space"])
              for name, path, manifest, bundle in zip(("warped", "aligned"), manifest_paths, (warped, aligned), bundles)}
    write_json(output / "inputs.json", inputs)
    try:
        warped, aligned = [compatible_manifest(manifest, path.parent, bundle["dataset_hash"])
                           for manifest, path, bundle in zip((warped, aligned), manifest_paths, bundles)]
        for name, manifest in zip(("warped", "aligned"), (warped, aligned)):
            inputs[name]["evaluation_dataset_hash"] = manifest["dataset_hash"]
            inputs[name]["newline_compatible"] = manifest["dataset_hash"] != inputs[name]["manifest_dataset_hash"]
        write_json(output / "inputs.json", inputs)
        totals, images, per_image = evaluate_system(warped, aligned, *bundles,
            alignment_root=args.alignment_root, alignment_source=args.alignment_source)
    except ValueError as exc:
        parser.error(f"{exc}\n입력 대조 기록: {output / 'inputs.json'}")
    sources = {name: dict(path=str(path.resolve()), sha256=file_hash(path), provenance=bundle["provenance"])
               for name, path, bundle in zip(("warped", "aligned"),
                   (args.warped_predictions, args.aligned_predictions), bundles)}
    write_json(output / "summary.json", dict(started_at=started, confidence=CONFIDENCE, filter=False,
        coordinate_space="warped_xyxy", alignment_source=args.alignment_source, sources=sources,
        dataset_hashes=dict(warped=warped["dataset_hash"], aligned=aligned["dataset_hash"]),
        split_hash=warped["split_hash"], inputs=inputs, results=totals))
    write_json(output / "routed_predictions.json", dict(coordinate_space="warped_xyxy", images=images))
    write_json(output / "per_image.json", per_image)
    flat = []
    for split, result in totals.items():
        for method, scores in result["scores"].items():
            for iou, score in scores.items():
                flat.append(dict(split=split, method=method, iou=iou, images=result["images"],
                    aligned=result["routes"].get("aligned", 0) if method == "system" else 0,
                    warped=result["routes"].get("warped", 0) if method == "system" else result["images"],
                    **score["classification"]))
    # 종류별 점수는 summary.json에 보존하고 CSV에는 전체 점수만 담는다.
    fields = [key for key in flat[0] if key != "per_class"]
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat)
    for row in flat:
        if row["iou"] == "0.3":
            print(f"{row['split']} {row['method']}: aligned={row['aligned']} warped={row['warped']} "
                  f"TP={row['tp']} FP={row['fp']} FN={row['fn']} F1={row['f1']}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
