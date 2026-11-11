"""AKAZE 유사변환의 매칭·왕복 검증 8개 조합을 비교한다.

전체 실행: python tools/akaze_similarity_compare.py --limit 0
출력: outputs/akaze_similarity_compare.csv (조합별 한 행, UTF-8 BOM)

기본 매칭은 기존 정방향 ratio test + 참조점 중복 제거다.
cross_check는 양쪽 최근접 일치, bidirectional_ratio는 양쪽 ratio 통과를 요구한다.
후자는 전자를 포함하므로 둘을 함께 켜도 매칭 결과는 같다.
cycle은 별도 역방향 매칭으로 추정한 변환과의 최대 왕복 오차가 상한을 넘으면
review로 분류한다. 일관되게 잘못된 두 변환은 통과할 수 있어 정답 보증이 아니다.
전체 오차는 review를 포함하며 cycle은 정방향 변환을 보정하지 않는다.
ok_under_3px(정확하게 통과한 수), ok_over_10px(크게 틀렸지만 통과한 수)를
함께 비교해야 과도한 거절로 통과율만 낮춘 조합을 좋다고 판단하지 않는다.
특징점은 이미지별 한 번 추출해 공유한다. 시간은 공통 추출 시간 + 각 조합의
매칭·추정·품질 검사 시간이며 파일 I/O와 정답 평가는 제외한다.
"""

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np

from akaze_register import estimate, evaluate, extract
from make_warped import DEFAULT_DATA, PROJECT_ROOT, imread_gray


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--warped", type=Path, default=PROJECT_ROOT / "dataset/warped_persp0")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs/akaze_similarity_compare.csv")
    parser.add_argument("--limit", type=int, default=30, help="0이면 전체")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--reference", choices=["temp", "test"], default="temp")
    parser.add_argument("--nfeatures", type=int, default=3000)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--ransac", type=float, default=3.0)
    parser.add_argument("--cycle-threshold", type=float, default=3.0,
                        help="양쪽 9×9 격자의 최대 왕복 오차 상한(px)")
    args = parser.parse_args()
    if (args.limit < 0 or args.nfeatures < 4 or args.threshold <= 0
            or not 0 < args.ratio < 1 or args.ransac <= 0 or args.cycle_threshold <= 0):
        parser.error("옵션 범위를 확인하세요")
    if args.out.exists():
        parser.error("출력 파일이 이미 있습니다. --out으로 다른 CSV 경로를 지정하세요")
    paths = sorted((args.warped / "labels").glob("*.json"))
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
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            for variant in variants:
                results[variant].append(dict(status="failed", input_failed=True))
            print(f"[{index+1}/{len(paths)}] {path.stem}: 입력 실패 ({exc})")
            continue
        start = time.perf_counter()
        try:
            cv2.setRNGSeed(0)
            kp_m, desc_m = extract(moving, detector)
            kp_r, desc_r = extract(reference, detector)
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
                         model="similarity", reference=args.reference, warped=str(args.warped.resolve()),
                         nfeatures=args.nfeatures, threshold=args.threshold, ratio=args.ratio,
                         ransac=args.ransac, cycle_threshold_px=args.cycle_threshold,
                         opencv_version=cv2.__version__, numpy_version=np.__version__,
                         opencv_threads=cv2.getNumThreads(),
                         timing="shared_feature_extraction_plus_variant; IO_and_GT_excluded"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"비교 CSV 저장: {args.out}")


if __name__ == "__main__":
    main()
