"""trainval.txt의 영상으로 AKAZE 8개 조합만 비교해 최우수 조합 설정을 저장한다.

실행: python tools/3-0_akaze_best.py
출력: outputs/akaze_inspection/comparison/{comparison.csv,best.json}
저장한 best.json 또는 기존 comparison.csv를 3-2_akaze_registration.py에 전달한다.
"""

import argparse
import importlib
import sys
import csv
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np

warped_io = importlib.import_module("0-1_make_warped")
sys.modules.setdefault("make_warped", warped_io)
registration = importlib.import_module("1-1_akaze_register")
estimate, evaluate, extract_features = registration.estimate, registration.evaluate, registration.extract
DEFAULT_DATA, PROJECT_ROOT = warped_io.DEFAULT_DATA, warped_io.PROJECT_ROOT
imread_gray, imwrite = warped_io.imread_gray, warped_io.imwrite
ROOT = PROJECT_ROOT


def select_matches(forward, reverse, ratio, cross_check, bidirectional):
    # 기본은 기존 코드와 동일한 정방향 ratio + 참조점 중복 제거다.
    candidates = [p[0] for p in forward
                  if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    reverse_best = {(p[0].trainIdx, p[0].queryIdx) for p in reverse if p}
    reverse_ratio = {(p[0].trainIdx, p[0].queryIdx) for p in reverse
                     if len(p) == 2 and p[0].distance < ratio * p[1].distance}
    unique = {}
    for match in sorted(candidates, key=lambda m: m.distance):
        pair = (match.queryIdx, match.trainIdx)
        if cross_check and pair not in reverse_best:
            continue
        if bidirectional and pair not in reverse_ratio:
            continue
        unique.setdefault(match.trainIdx, match)
    return list(unique.values())


def fit_matches(matches, kp_a, kp_b, threshold):
    if len(matches) < 4:
        raise ValueError("대응점 부족")
    src = np.float32([kp_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    cv2.setRNGSeed(0)
    matrix, mask = estimate(src, dst, "similarity", threshold)
    if matrix is None or mask is None or int(mask.sum()) < 4:
        raise ValueError("변환 추정 실패")
    if not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
        raise ValueError("유효하지 않은 변환")
    return matrix / matrix[2, 2], src, dst, mask.ravel().astype(bool)


def grid(shape):
    h, w = shape
    return np.float32([(x, y) for y in np.linspace(0, h - 1, 9)
                       for x in np.linspace(0, w - 1, 9)]).reshape(-1, 1, 2)


def cycle_error(forward, backward, moving_shape, reference_shape):
    # 역행렬을 쓰면 항상 항등변환이 되므로 역방향은 따로 추정한다.
    errors = []
    for shape, first, second in [(moving_shape, forward, backward),
                                  (reference_shape, backward, forward)]:
        points = grid(shape)
        restored = cv2.perspectiveTransform(cv2.perspectiveTransform(points, first), second)
        errors.extend(np.linalg.norm(restored - points, axis=2).ravel())
    return float(np.max(errors))


def run_variant(moving, reference, features, args, cross, bidirectional, cycle):
    kp_m, desc_m, kp_r, desc_r = features
    if desc_m is None or desc_r is None:
        raise ValueError("특징점 기술자 부족")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = matcher.knnMatch(desc_m, desc_r, k=2)
    reverse = matcher.knnMatch(desc_r, desc_m, k=2) if cross or bidirectional or cycle else []
    matches = select_matches(forward, reverse, args.ratio, cross, bidirectional)
    matrix, src, dst, inliers = fit_matches(matches, kp_m, kp_r, args.ransac)
    coverage = cv2.contourArea(cv2.convexHull(dst[inliers].reshape(-1, 2))) / reference.size
    h, w = moving.shape
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, matrix)
    area_ratio = abs(cv2.contourArea(projected)) / reference.size
    geometry_ok = bool(np.isfinite(projected).all() and cv2.isContourConvex(projected)
                       and 0.5 < area_ratio < 2.0
                       and np.max(np.abs(projected)) < 2 * max(reference.shape))
    record = dict(matrix=matrix, status="ok" if inliers.sum() >= 10 and coverage >= 0.1
                  and geometry_ok else "review", cycle_rejected=False, cycle_error_px=None)
    if cycle:
        try:
            backward_matches = select_matches(reverse, forward, args.ratio, cross, bidirectional)
            backward, *_ = fit_matches(backward_matches, kp_r, kp_m, args.ransac)
            error = cycle_error(matrix, backward, moving.shape, reference.shape)
            record["cycle_error_px"] = error if np.isfinite(error) else None
            record["cycle_rejected"] = not np.isfinite(error) or error > args.cycle_threshold
        except (ValueError, cv2.error):
            record["cycle_rejected"] = True
        # 정방향 변환은 존재하므로 왕복 검증 탈락은 failed 대신 review다.
        if record["cycle_rejected"]:
            record["status"] = "review"
    return record


def summarize(records):
    errors = [r["grid_error_px"] for r in records if r.get("grid_error_px") is not None]
    ok_errors = [r["grid_error_px"] for r in records
                 if r["status"] == "ok" and r.get("grid_error_px") is not None]
    times = [r["time_ms"] for r in records if r.get("time_ms") is not None]
    cycles = [r["cycle_error_px"] for r in records if r.get("cycle_error_px") is not None]
    stats = {"total": len(records), **{s: sum(r["status"] == s for r in records)
                                      for s in ("ok", "review", "failed")},
             "evaluated": len(errors), "ok_evaluated": len(ok_errors),
             "input_failed": sum(r.get("input_failed", False) for r in records),
             "cycle_rejected": sum(r.get("cycle_rejected", False) for r in records),
             "grid_error_under_3px": sum(e < 3 for e in errors),
             "ok_under_3px": sum(e < 3 for e in ok_errors),
             "ok_over_10px": sum(e > 10 for e in ok_errors),
             "ok_over_10px_rate": sum(e > 10 for e in ok_errors) / len(ok_errors) if ok_errors else None}
    for name, values in [("grid_error", errors), ("ok_grid_error", ok_errors)]:
        for suffix, function in [("mean", np.mean), ("median", np.median), ("max", np.max)]:
            stats[f"{name}_{suffix}_px"] = float(function(values)) if values else None
    stats.update(failed_rate=stats["failed"] / len(records),
                 ok_rate=stats["ok"] / len(records),
                 time_mean_ms=float(np.mean(times)) if times else None,
                 time_p95_ms=float(np.percentile(times, 95)) if times else None,
                 cycle_error_mean_px=float(np.mean(cycles)) if cycles else None)
    return stats


def apply_white_policy(record, test_image):
    white_pixels = int(np.count_nonzero(test_image >= 128))
    record.update(alignment_status=record["status"], alignment_reason=record.get("reason"),
                  white_percent=100 * white_pixels / test_image.size,
                  white_forced_ok=white_pixels * 100 > 99.7 * test_image.size)
    if record["white_forced_ok"]:
        record.update(status="ok", reason="white_over_99_7_percent")


def trainval_paths(paths, split_text):
    ids = set()
    for line in split_text.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"잘못된 trainval.txt 행: {line}")
        ids.add(Path(fields[0]).stem)
    return [path for path in paths if path.stem in ids]


def choose_best(rows):
    return min(rows, key=lambda r: (r["ok_over_10px"], -r["ok_under_3px"], r["failed"],
                                   sum(r[k] for k in ("cross_check", "bidirectional_ratio", "cycle_check"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--warped", type=Path, default=PROJECT_ROOT / "dataset/warped_persp0")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs/akaze_inspection/comparison")
    parser.add_argument("--limit", type=int, default=0, help="0 = all trainval images")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--reference", choices=["temp"], default="temp")
    parser.add_argument("--nfeatures", type=int, default=3000)
    parser.add_argument("--threshold", type=float, default=.001)
    parser.add_argument("--ratio", type=float, default=.80)
    parser.add_argument("--ransac", type=float, default=3.)
    parser.add_argument("--cycle-threshold", type=float, default=3.)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if (args.limit < 0 or args.nfeatures < 4 or not 0 < args.ratio < 1
            or any(not np.isfinite(v) or v <= 0 for v in (args.threshold, args.ransac, args.cycle_threshold))):
        parser.error("Invalid comparison options")
    if args.out.exists():
        parser.error("Output folder exists; choose a new --out")
    paths = sorted((args.warped / "labels").glob("*.json"))
    try:
        split_list = args.warped / "trainval.txt"
        if not split_list.exists():
            split_list = args.data / "trainval.txt"
        paths = trainval_paths(paths, split_list.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        parser.error(f"조합 비교용 trainval 목록을 읽지 못했습니다: {exc}")
    if args.ids:
        paths = [p for p in paths if p.stem in args.ids]
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error("처리할 라벨이 없습니다")
    factory = getattr(getattr(cv2, "xfeatures2d", None), "AKAZE_create", None)
    if factory is None:
        parser.error("기존 코드와 같은 OpenCV 5 contrib의 xfeatures2d.AKAZE_create가 필요합니다")
    detector = factory(threshold=args.threshold, max_points=args.nfeatures)
    variants = list(itertools.product([False, True], repeat=3))
    results = {v: [] for v in variants}
    for index, path in enumerate(paths):
        try:
            label = json.loads(path.read_text(encoding="utf-8"))
            if label["H_direction"] != "test_to_warped":
                raise ValueError("지원하지 않는 정답 H 방향")
            moving = imread_gray(args.warped / "images" / label["out_image"])
            reference = imread_gray(args.data / label[f"src_{args.reference}"])
            test_image = imread_gray(args.data / label["src_test"])
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            for variant in variants:
                results[variant].append(dict(status="failed", input_failed=True))
            print(f"[{index+1}/{len(paths)}] {path.stem}: 입력 실패 ({exc})")
            continue
        start = time.perf_counter()
        try:
            cv2.setRNGSeed(0)
            kp_m, desc_m = extract_features(moving, detector)
            kp_r, desc_r = extract_features(reference, detector)
            features = kp_m, desc_m, kp_r, desc_r
            extraction_error = None
        except cv2.error as exc:
            extraction_error = str(exc)
        feature_ms = (time.perf_counter() - start) * 1000
        # 실행 순서를 순환해 특정 조합이 항상 먼저 실행되는 편향을 줄인다.
        order = variants[index % 8:] + variants[:index % 8]
        for variant in order:
            start = time.perf_counter()
            try:
                if extraction_error:
                    raise ValueError(extraction_error)
                record = run_variant(moving, reference, features, args, *variant)
            except (ValueError, cv2.error) as exc:
                record = dict(status="failed", error=str(exc))
            record["time_ms"] = feature_ms + (time.perf_counter() - start) * 1000
            apply_white_policy(record, test_image)
            # 정답 평가는 시간 측정과 품질 판정 이후에 수행한다.
            if "matrix" in record:
                error = evaluate(record.pop("matrix"), label, reference.shape)
                record["grid_error_px"] = error if error is not None and np.isfinite(error) else None
            results[variant].append(record)
        print(f"[{index+1}/{len(paths)}] {path.stem}: 8개 조합 완료")
    rows = []
    for variant in variants:
        cross, bidirectional, cycle = variant
        name = "+".join(n for n, enabled in zip(["cross_check", "bidirectional_ratio", "cycle"], variant)
                        if enabled) or "baseline"
        rows.append(dict(variant=name, cross_check=cross, bidirectional_ratio=bidirectional,
                         cycle_check=cycle, **summarize(results[variant]),
                         data=str(args.data.resolve()), selection_split="trainval", comparison_ids="|".join(p.stem for p in paths),
                         model="similarity", reference=args.reference, warped=str(args.warped.resolve()),
                         nfeatures=args.nfeatures, threshold=args.threshold, ratio=args.ratio,
                         ransac=args.ransac, cycle_threshold_px=args.cycle_threshold,
                         opencv_version=cv2.__version__, numpy_version=np.__version__,
                         opencv_threads=cv2.getNumThreads(),
                         timing="shared_feature_extraction_plus_variant; IO_and_GT_excluded"))
    args.out.mkdir(parents=True)
    comparison_out = args.out / "comparison.csv"
    with comparison_out.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"비교 CSV 저장: {comparison_out}")
    best = choose_best(rows)
    best["selection_rule"] = "min ok_over_10px, max ok_under_3px, min failed, min enabled options"
    (args.out / "best.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Selected variant: {best['variant']} -> {args.out / 'best.json'}")


def self_check():
    paths = [Path("train.json"), Path("test.json")]
    assert trainval_paths(paths, "group/train.jpg group/train.txt\n") == paths[:1]
    assert trainval_paths(paths, "") == []
    base = dict(ok_over_10px=0, ok_under_3px=10, failed=1,
                cross_check=False, bidirectional_ratio=True, cycle_check=False)
    for change in (dict(ok_over_10px=1), dict(ok_under_3px=9), dict(failed=2), dict(cross_check=True)):
        assert choose_best([{**base, **change}, base]) is base
    print("Trainval selection and variant ranking: OK")


if __name__ == "__main__":
    main()
