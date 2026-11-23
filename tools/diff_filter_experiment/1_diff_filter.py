"""YOLO 예측 후처리: 템플릿 차이 필터 (실험용, 폴더째 지워도 다른 코드에 영향 없음).

YOLO가 결함이라고 한 상자 안을 정상 기준 영상(temp)과 비교해, 차이가 거의 없으면 지운다.
처음 보는 기판의 정상 구멍을 pin-hole로 잡는 것 같은 오탐을 줄이려는 실험이다.

규칙
- temp는 정답 H가 아니라 3-2의 '자동' AKAZE H(diagnosis.json)로만 맞춘다. 수동 보정 H는 쓰지 않는다.
  자동 H가 없거나 자동 정합이 실패한 이미지는 필터를 건너뛰고 YOLO 결과를 그대로 둔다.
- 설정(confidence 임계값, 최소 차이 픽셀 수, 정렬 허용 오차)은 val에서만 고르고 test에는 그대로 적용한다.
- 채점은 6-3_compare_detectors.py와 같은 함수(IoU 0.3, 종류 일치)를 쓴다.

좌표계
- warped_inverse_H: 검사 영상은 틀어진 영상. temp를 자동 H의 역행렬로 틀어진 좌표에 맞춘다.
- aligned_H: 검사 영상은 이미 정합된 영상(temp 좌표). temp를 그대로 비교한다.
  이 데이터셋의 정합 영상은 1_prepare.py가 만들 때 수동 보정 H를 쓴 경우가 있다(val·test 29장). 보고서에 표시한다.

사용 예
    python tools/diff_filter_experiment/1_diff_filter.py --self-check
    python tools/diff_filter_experiment/1_diff_filter.py \
        --dataset dataset/DeepPCB-resplit/warped_inverse_H \
        --predictions outputs/yolo_resplit_experiment/training/warped_inverse_H/predictions_날짜시간/predictions.json
"""

import argparse
import copy
import csv
import importlib
from pathlib import Path
import sys

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from detection_experiment import (ROOT, load_manifest, read_json, save_predictions,  # noqa: E402
                                  validate_predictions, write_json)
from run_paths import create_run_directory  # noqa: E402

compare = importlib.import_module("6-3_compare_detectors")

CONFIDENCE_GRID = [step / 20 for step in range(1, 20)]
MIN_PIXELS_GRID = [0, 1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64]
TOLERANCE_GRID = [1, 2, 3]
BINARY_LEVEL = 128   # 이진 영상: 128 미만 = 배선(동박)


def read_gray(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"영상을 읽지 못했습니다 {path}")
    return image


def automatic_alignment(record):
    """1_prepare가 기록한 정합 경로 옆의 자동 diagnosis.json에서 자동 H만 꺼낸다."""
    alignment = record.get("alignment") or {}
    path = Path(alignment.get("path", ""))
    diagnosis_path = path if path.name == "diagnosis.json" else path.with_name("diagnosis.json")
    if not diagnosis_path.is_file():
        return None, "자동 정합 기록 없음"
    diagnosis = read_json(diagnosis_path)
    if diagnosis.get("id") != record["id"] or diagnosis.get("H_direction") != "warped_to_reference":
        raise ValueError(f"자동 정합 기록이 다른 이미지입니다 {diagnosis_path}")
    matrix = diagnosis.get("H")
    if diagnosis.get("status") == "failed" or matrix is None:
        return None, f"자동 정합 실패({diagnosis.get('reason')})"
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
        return None, "자동 H 불량"
    return matrix, None


def template_path(manifest, record):
    resplit = manifest["resplit"]
    label = read_json(Path(resplit["source"]) / "labels" / f"{record['id']}.json")
    return Path(resplit["originals"]) / label["src_temp"]


def change_maps(image, template, valid):
    """정렬 허용 오차마다 '정상 영상과 다른 픽셀' 지도를 만든다.

    검사 영상의 배선인데 temp에서 반경 안에 배선이 없거나, 검사 영상의 바탕인데 temp에서 반경 안에 바탕이 없으면 다른 픽셀이다.
    1~2px 정렬 오차로 배선 테두리가 전부 차이로 잡히는 것을 막는다.
    """
    copper = image < BINARY_LEVEL
    template_copper = (template < BINARY_LEVEL).astype(np.uint8)
    template_background = 1 - template_copper
    maps = {}
    for radius in TOLERANCE_GRID:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        near_copper = cv2.dilate(template_copper, kernel).astype(bool)
        near_background = cv2.dilate(template_background, kernel).astype(bool)
        changed = (copper & ~near_copper) | (~copper & ~near_background)
        maps[radius] = (changed & valid).astype(np.uint8)
    return maps


def box_changes(maps, bbox):
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    height, width = next(iter(maps.values())).shape
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return {radius: 0 for radius in maps}
    return {radius: int(change[y1:y2, x1:x2].sum()) for radius, change in maps.items()}


def score_predictions(manifest, dataset, bundle):
    """예측 상자마다 허용 오차별 차이 픽셀 수를 붙인다. 필터를 못 쓰는 이미지는 None."""
    records = {r["id"]: r for r in manifest["records"]}
    aligned_input = manifest["coordinate_space"] == "aligned_xyxy"
    scored, skipped = [], []
    for image_result in bundle["images"]:
        record = records[image_result["id"]]
        entry = dict(id=record["id"], split=record["split"], status=image_result["status"],
                     truth=record["truth"], predictions=copy.deepcopy(image_result["predictions"]),
                     filter_applied=False, skip_reason=None,
                     manual_dataset_alignment=(record.get("alignment") or {}).get("method") == "manual")
        if image_result["status"] != "ok":
            entry["skip_reason"] = "YOLO 처리 실패"
        else:
            image = read_gray(dataset / record["image"])
            height, width = image.shape
            template = read_gray(template_path(manifest, record))
            if aligned_input:
                # 정합 영상은 이미 temp 좌표다. 정합할 때 영상 밖에서 들어온 흰 채움 영역은 비교하지 않는다.
                # 채움 영역은 정합 영상을 만들 때 실제로 쓴 H(manifest 기록)로 계산한다. 검사 판단에 쓰는 값이 아니다.
                used = np.asarray(record["alignment"]["H"], dtype=np.float64)
                valid = cv2.warpPerspective(np.full_like(image, 255), used, (width, height),
                                            flags=cv2.INTER_NEAREST, borderValue=0) > 0
                reason = None
            else:
                matrix, reason = automatic_alignment(record)
                if matrix is not None:
                    inverse = np.linalg.inv(matrix)
                    template = cv2.warpPerspective(template, inverse, (width, height),
                                                   flags=cv2.INTER_NEAREST, borderValue=255)
                    valid = cv2.warpPerspective(np.full_like(image, 255), inverse, (width, height),
                                                flags=cv2.INTER_NEAREST, borderValue=0) > 0
            if reason:
                entry["skip_reason"] = reason
            else:
                maps = change_maps(image, template, valid)
                for prediction in entry["predictions"]:
                    prediction["changed_pixels"] = box_changes(maps, prediction["bbox"])
                entry["filter_applied"] = True
        if not entry["filter_applied"]:
            skipped.append(dict(id=entry["id"], split=entry["split"], reason=entry["skip_reason"]))
        scored.append(entry)
    return scored, skipped


def kept(entry, confidence, min_pixels, radius):
    result = []
    for prediction in entry["predictions"]:
        if prediction["score"] < confidence:
            continue
        if entry["filter_applied"] and min_pixels and prediction["changed_pixels"][radius] < min_pixels:
            continue
        result.append(prediction)
    return result


def evaluate(scored, split, confidence, min_pixels, radius):
    rows = [compare.evaluate_image(kept(entry, confidence, min_pixels, radius), entry["truth"], .3)
            for entry in scored if entry["split"] == split]
    return compare.aggregate(rows)


def choose(scored):
    """val에서 기준선(필터 없음)과 필터 설정을 고른다. 동률이면 앞쪽(약한 필터)을 유지한다."""
    baseline_trials = []
    for confidence in CONFIDENCE_GRID:
        baseline_trials.append(dict(confidence=confidence, min_pixels=0, radius=None,
                                    **evaluate(scored, "val", confidence, 0, TOLERANCE_GRID[0])["classification"]))
    baseline = max(baseline_trials, key=lambda r: r["f1"] or 0)
    trials = []
    for radius in TOLERANCE_GRID:
        for min_pixels in MIN_PIXELS_GRID[1:]:
            for confidence in CONFIDENCE_GRID:
                trials.append(dict(confidence=confidence, min_pixels=min_pixels, radius=radius,
                                   **evaluate(scored, "val", confidence, min_pixels, radius)["classification"]))
    best = max(trials, key=lambda r: r["f1"] or 0)
    if (best["f1"] or 0) <= (baseline["f1"] or 0):
        best = dict(baseline)   # 필터가 val에서 이득이 없으면 쓰지 않는다
    return baseline, best, baseline_trials + trials


def removed_detail(scored, split, confidence, min_pixels, radius):
    """필터가 지운 상자가 원래 맞은 것(TP)이었는지 틀린 것(FP)이었는지 센다."""
    removed_tp = removed_fp = 0
    for entry in scored:
        if entry["split"] != split or not entry["filter_applied"] or not min_pixels:
            continue
        before = kept(entry, confidence, 0, radius)
        after = kept(entry, confidence, min_pixels, radius)
        if len(before) == len(after):
            continue
        tp_before = compare.evaluate_image(before, entry["truth"], .3)["classification"]["tp"]
        tp_after = compare.evaluate_image(after, entry["truth"], .3)["classification"]["tp"]
        removed_tp += tp_before - tp_after
        removed_fp += (len(before) - len(after)) - (tp_before - tp_after)
    return dict(removed_true_detections=removed_tp, removed_false_detections=removed_fp)


def summarize(scored, setting):
    result = {}
    for split in ("val", "test"):
        metrics = evaluate(scored, split, setting["confidence"], setting["min_pixels"], setting["radius"] or 1)
        result[split] = dict(classification=metrics["classification"], per_class=metrics["per_class"],
                             **removed_detail(scored, split, setting["confidence"], setting["min_pixels"],
                                              setting["radius"] or 1))
    return result


def write_report(output, baseline, best, trials, before, after, skipped, scored):
    keys = ["confidence", "min_pixels", "radius", "tp", "fp", "fn", "precision", "recall", "f1"]
    with (output / "val_trials.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trials)
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "setting", "class", "tp", "fp", "fn", "precision", "recall", "f1"])
        for split in ("val", "test"):
            for label, result in (("baseline", before), ("filtered", after)):
                rows = [("all", result[split]["classification"])] + [(c["class_name"], c) for c in result[split]["per_class"]]
                for name, m in rows:
                    writer.writerow([split, label, name, m["tp"], m["fp"], m["fn"], m["precision"], m["recall"], m["f1"]])
    with (output / "skipped.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "split", "reason"])
        writer.writeheader()
        writer.writerows(skipped)
    print(f"기준선(필터 없음) val에서 고른 confidence {baseline['confidence']}")
    print(f"필터 설정 val에서 고름: confidence {best['confidence']}, 최소 차이 픽셀 {best['min_pixels']}, 허용 오차 {best['radius']}px")
    for split in ("val", "test"):
        b, a = before[split]["classification"], after[split]["classification"]
        print(f"[{split}] 필터 전 TP {b['tp']} FP {b['fp']} FN {b['fn']} F1 {b['f1']:.4f} → "
              f"필터 후 TP {a['tp']} FP {a['fp']} FN {a['fn']} F1 {a['f1']:.4f} "
              f"(지운 상자: 오탐 {after[split]['removed_false_detections']}, 정탐 {after[split]['removed_true_detections']})")
    manual = sum(e["manual_dataset_alignment"] for e in scored if e["split"] != "train")
    print(f"필터 건너뜀 {len(skipped)}장 · 데이터셋 생성에 수동 H가 쓰인 val/test {manual}장")


def run(args):
    dataset = args.dataset.resolve()
    manifest = load_manifest(dataset)
    if "resplit" not in manifest:
        raise ValueError("DeepPCB-resplit 데이터셋(1_prepare.py 결과)이 필요합니다")
    bundle = read_json(args.predictions)
    validate_predictions(bundle, manifest)
    if bundle["method"] == "rf":
        raise ValueError("confidence가 있는 딥러닝 예측(YOLO·RF-DETR)만 지원합니다")
    scored, skipped = score_predictions(manifest, dataset, bundle)
    baseline, best, trials = choose(scored)
    before, after = summarize(scored, baseline), summarize(scored, best)
    output, started = create_run_directory(args.output / "filter")
    write_report(output, baseline, best, trials, before, after, skipped, scored)
    # 6-3에서 다시 채점할 수 있게, 고른 필터로 지운 상자만 뺀 예측 파일도 저장한다(confidence 0.05 이상 유지).
    filtered = copy.deepcopy(bundle)
    by_id = {e["id"]: e for e in scored}
    for image in filtered["images"]:
        image["predictions"] = [{k: v for k, v in p.items() if k != "changed_pixels"}
                                for p in kept(by_id[image["id"]], 0, best["min_pixels"], best["radius"] or 1)]
    filtered["provenance"] = dict(bundle["provenance"], template_diff_filter=dict(
        min_pixels=best["min_pixels"], radius=best["radius"], chosen_on="val", alignment="automatic AKAZE H only"))
    save_predictions(output, filtered, manifest)
    write_json(output / "summary.json", dict(
        started_at=started, dataset=str(dataset), predictions=str(args.predictions.resolve()),
        coordinate_space=manifest["coordinate_space"], dataset_hash=manifest["dataset_hash"],
        grids=dict(confidence=CONFIDENCE_GRID, min_pixels=MIN_PIXELS_GRID, radius=TOLERANCE_GRID),
        baseline=baseline, filter=best, before=before, after=after, skipped=skipped))
    print(f"결과 저장 {output}")


def self_check(args):
    """학습 결과 없이 동작 확인: 정답 상자(맞는 예측)와 정상 영역에 놓은 가짜 상자(오탐)로 필터를 시험한다."""
    dataset = args.dataset.resolve()
    manifest = load_manifest(dataset, verify_files=False)
    rng = np.random.default_rng(0)
    images = []
    for record in manifest["records"]:
        if record["split"] not in ("val", "test"):
            continue
        predictions = [dict(bbox=list(t["bbox"]), class_id=t["class_id"], score=.9) for t in record["truth"]]
        for _ in range(2):   # 결함과 겹치지 않는 임의 위치에 가짜 상자
            x, y = rng.integers(40, record["width"] - 80, size=2)
            box = [float(x), float(y), float(x + 30), float(y + 30)]
            if all(compare.evaluation.evaluate_boxes([box], [t["bbox"]], .01)["tp"] == 0 for t in record["truth"]):
                predictions.append(dict(bbox=box, class_id=5, score=.6))
        images.append(dict(id=record["id"], split=record["split"], status="ok", predictions=predictions, time_ms=None, error=None))
    bundle = dict(method="yolo", images=images, provenance=dict(minimum_score=.05))
    scored, skipped = score_predictions(manifest, dataset, bundle)
    true_pixels = [p["changed_pixels"][2] for e in scored if e["filter_applied"] for p in e["predictions"] if p["score"] == .9]
    fake_pixels = [p["changed_pixels"][2] for e in scored if e["filter_applied"] for p in e["predictions"] if p["score"] == .6]
    print(f"정답 상자 {len(true_pixels)}개 차이 픽셀 중앙값 {np.median(true_pixels):.0f} · "
          f"가짜 상자 {len(fake_pixels)}개 중앙값 {np.median(fake_pixels):.0f} (허용 오차 2px)")
    for threshold in (3, 8, 16):
        print(f"  최소 {threshold}px 기준: 정답 상자 남음 {np.mean(np.array(true_pixels) >= threshold):.1%}, "
              f"가짜 상자 지워짐 {np.mean(np.array(fake_pixels) < threshold):.1%}")
    print(f"필터 건너뜀 {len(skipped)}장: {sorted({s['reason'] for s in skipped})}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset/DeepPCB-resplit/warped_inverse_H")
    parser.add_argument("--predictions", type=Path, help="6-4 predict가 만든 predictions.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/diff_filter_experiment")
    parser.add_argument("--self-check", action="store_true", help="학습 결과 없이 정답·가짜 상자로 동작 확인")
    args = parser.parse_args()
    if args.self_check:
        self_check(args)
    elif args.predictions is None:
        parser.error("--predictions가 필요합니다 (동작 확인만 하려면 --self-check)")
    else:
        run(args)


if __name__ == "__main__":
    main()
