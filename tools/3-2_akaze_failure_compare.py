"""양방향 ratio AKAZE 유사변환의 실패 개선 설정 5개를 비교한다.

python tools/3-2_akaze_failure_compare.py --limit 0
각 설정을 전체 입력에 독립 적용한다. 실패 시 자동 재시도 파이프라인은 아니다.
CSV의 failed_to_*는 기준 설정에서 실패한 동일 ID의 상태 변화다.
기준은 양방향 ratio 0.75이며, 단방향 기본 매칭과 혼동하지 않는다.
오차 3px 미만·10px 초과는 분석 기준이며 추론이나 품질 판정에 사용하지 않는다.
특징점은 같은 검출 설정끼리 공유하고 시간에는 공유 추출 시간을 합산한다.
PNG/개별 JSON은 저장하지 않으며 CSV에 분석용 ID 목록도 함께 기록한다.
"""

import argparse
import importlib
import csv
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

comparison = importlib.import_module("3-1_akaze_best")
evaluate, extract = comparison.evaluate, comparison.extract_features
run_variant, summarize = comparison.run_variant, comparison.summarize
DEFAULT_DATA, PROJECT_ROOT, imread_gray = comparison.DEFAULT_DATA, comparison.PROJECT_ROOT, comparison.imread_gray


SETTINGS = [
    ("baseline_bidirectional", 0.001, 0.75),
    ("threshold_0.0005", 0.0005, 0.75),
    ("threshold_0.0003", 0.0003, 0.75),
    ("ratio_0.80", 0.001, 0.80),
    ("ratio_0.85", 0.001, 0.85),
]
FAILURE_REASONS = ("input", "feature", "matches", "estimation", "invalid_transform", "opencv", "other")


def failure_reason(exc):
    if isinstance(exc, cv2.error):
        return "opencv"
    return {"특징점 기술자 부족": "feature", "대응점 부족": "matches",
            "변환 추정 실패": "estimation", "유효하지 않은 변환": "invalid_transform"}.get(str(exc), "other")


def good(record):
    error = record.get("grid_error_px")
    return record["status"] == "ok" and error is not None and error < 3


def bad(record):
    error = record.get("grid_error_px")
    return record["status"] == "ok" and error is not None and error > 10


def transitions(baseline, current):
    # ID 목록도 남겨 개별 이미지의 복구와 악화를 추적한다.
    groups = {name: [] for name in ["failed_to_ok", "failed_to_review", "failed_still_failed",
                                   "failed_to_ok_under_3px", "failed_to_ok_over_10px",
                                   "baseline_ok_to_non_ok", "baseline_good_lost",
                                   "new_good", "new_bad", "baseline_ok_error_worsened_over_1px"]}
    for before, after in zip(baseline, current):
        image_id = after["id"]
        if before["status"] == "failed":
            key = {"ok": "failed_to_ok", "review": "failed_to_review", "failed": "failed_still_failed"}[after["status"]]
            groups[key].append(image_id)
            if good(after):
                groups["failed_to_ok_under_3px"].append(image_id)
            if bad(after):
                groups["failed_to_ok_over_10px"].append(image_id)
        if before["status"] == "ok" and after["status"] != "ok":
            groups["baseline_ok_to_non_ok"].append(image_id)
        if good(before) and not good(after):
            groups["baseline_good_lost"].append(image_id)
        if not good(before) and good(after):
            groups["new_good"].append(image_id)
        if not bad(before) and bad(after):
            groups["new_bad"].append(image_id)
        if (before["status"] == after["status"] == "ok"
                and before.get("grid_error_px") is not None and after.get("grid_error_px") is not None
                and after["grid_error_px"] > before["grid_error_px"] + 1):
            groups["baseline_ok_error_worsened_over_1px"].append(image_id)
    result = {}
    for name, ids in groups.items():
        result[name] = len(ids)
        result[name + "_ids"] = "|".join(ids)
    result["net_good_gain"] = result["new_good"] - result["baseline_good_lost"]
    return result


def compare(paths, args, factory):
    detectors = {t: factory(threshold=t, max_points=args.nfeatures) for _, t, _ in SETTINGS}
    results = {name: [] for name, _, _ in SETTINGS}
    for index, path in enumerate(paths):
        try:
            label = json.loads(path.read_text(encoding="utf-8"))
            if label["H_direction"] != "test_to_warped":
                raise ValueError("지원하지 않는 정답 H 방향")
            truth = np.asarray(label["H"], dtype=float)
            if truth.shape != (3, 3) or not np.isfinite(truth).all():
                raise ValueError("정답 H 형식 오류")
            moving = imread_gray(args.warped / "images" / label["out_image"])
            reference = imread_gray(args.data / label[f"src_{args.reference}"])
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            for name, _, _ in SETTINGS:
                results[name].append(dict(id=path.stem, status="failed", input_failed=True,
                                          failure_reason="input", error=str(exc)))
            print(f"[{index+1}/{len(paths)}] {path.stem}: 입력 실패")
            continue
        cache = {}
        # 순서를 순환하고 동일 threshold의 특징점만 공유한다.
        offset = index % len(SETTINGS)
        for name, threshold, ratio in SETTINGS[offset:] + SETTINGS[:offset]:
            if threshold not in cache:
                started = time.perf_counter()
                try:
                    cv2.setRNGSeed(0)
                    km, dm = extract(moving, detectors[threshold])
                    kr, dr = extract(reference, detectors[threshold])
                    features, extraction_error = (km, dm, kr, dr), None
                except cv2.error as exc:
                    features, extraction_error = None, exc
                cache[threshold] = features, extraction_error, (time.perf_counter() - started) * 1000
            features, extraction_error, feature_ms = cache[threshold]
            started = time.perf_counter()
            try:
                if extraction_error is not None:
                    raise extraction_error
                params = SimpleNamespace(ratio=ratio, ransac=args.ransac)
                record = run_variant(moving, reference, features, params,
                                     cross=False, bidirectional=True, cycle=False)
            except (ValueError, cv2.error) as exc:
                record = dict(status="failed", failure_reason=failure_reason(exc), error=str(exc))
            record.update(id=path.stem, time_ms=feature_ms + (time.perf_counter() - started) * 1000)
            if features is not None:
                record.update(keypoints_warped=len(features[0]), keypoints_reference=len(features[2]))
            if "matrix" in record:
                error = evaluate(record.pop("matrix"), label, reference.shape)
                record["grid_error_px"] = error if error is not None and np.isfinite(error) else None
            results[name].append(record)
        print(f"[{index+1}/{len(paths)}] {path.stem}: 5개 설정 완료")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--warped", type=Path, default=PROJECT_ROOT / "dataset/warped_persp0")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs/akaze_failure_compare.csv")
    parser.add_argument("--limit", type=int, default=30, help="0이면 전체")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--reference", choices=["temp", "test"], default="temp")
    parser.add_argument("--nfeatures", type=int, default=3000)
    parser.add_argument("--ransac", type=float, default=3.0)
    args = parser.parse_args()
    if args.limit < 0 or args.nfeatures < 4 or not np.isfinite(args.ransac) or args.ransac <= 0:
        parser.error("옵션 범위를 확인하세요")
    if args.out.exists():
        parser.error("이미 존재하는 CSV입니다. --out으로 새 경로를 지정하세요")
    paths = sorted((args.warped / "labels").glob("*.json"))
    if args.ids:
        paths = [p for p in paths if p.stem in args.ids]
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error("처리할 라벨이 없습니다")
    factory = getattr(getattr(cv2, "xfeatures2d", None), "AKAZE_create", None)
    if factory is None:
        parser.error("OpenCV 5 contrib의 xfeatures2d.AKAZE_create가 필요합니다")
    results = compare(paths, args, factory)
    baseline = results[SETTINGS[0][0]]
    rows = []
    for name, threshold, ratio in SETTINGS:
        records = results[name]
        row = dict(setting=name, threshold=threshold, ratio=ratio, nfeatures=args.nfeatures,
                   **summarize(records), **transitions(baseline, records))
        for reason in FAILURE_REASONS:
            ids = [r["id"] for r in records if r.get("failure_reason") == reason]
            row[f"failed_{reason}"] = len(ids)
            row[f"failed_{reason}_ids"] = "|".join(ids)
        for field in ("keypoints_warped", "keypoints_reference"):
            values = [r[field] for r in records if field in r]
            row[f"mean_{field}"] = float(np.mean(values)) if values else None
            row[f"at_feature_cap_{field}"] = sum(v >= args.nfeatures for v in values)
        row.update(model="similarity", bidirectional_ratio=True, cross_check=False, cycle_check=False,
                   reference=args.reference, data=str(args.data.resolve()), warped=str(args.warped.resolve()),
                   ransac=args.ransac, python_version=platform.python_version(),
                   opencv_version=cv2.__version__, numpy_version=np.__version__,
                   opencv_threads=cv2.getNumThreads(),
                   selected_ids="|".join(p.stem for p in paths),
                   timing="shared_threshold_features_plus_matching_fit_quality; IO_GT_excluded")
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"비교 CSV 저장: {args.out}")


if __name__ == "__main__":
    main()
