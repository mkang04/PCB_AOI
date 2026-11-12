"""AKAZE 조합 비교 → 최우수 정합 → 칸별 ECC 미세 보정 → 결함 추출·평가.

Run all: python tools/akaze_inspection.py
Self-check: python tools/akaze_inspection.py --self-check
Output: outputs/akaze_inspection/registration and outputs/akaze_inspection/defects.
8개 조합 선택은 trainval.txt의 ID만 사용한다. 선택한 조합의 정합·추출은 전체에 적용한다.
comparison.csv는 미세 보정 전 전체 정합을 비교한다. ECC는 선택된 조합에 적용한다.
H는 전체 변환이며, ECC 이동량은 local에 별도로 기록한다.
흰색 비율로 강제 ok인 영상도 결함 추출한다. 원래 정합이 불량하면 원본 test를 temp와 비교한다.
"""

import argparse
import importlib
import math
import sys
import csv
import itertools
import json
import platform
from contextlib import ExitStack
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", action="store_true", help="Compatibility flag; diagnosis is always saved")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--warped", type=Path, default=PROJECT_ROOT / "dataset/warped_persp0")
    parser.add_argument("--out", type=Path,
                        default=PROJECT_ROOT / "outputs/akaze_inspection",
                        help="비교 및 실패·review 진단 결과를 저장할 새 폴더")
    parser.add_argument("--limit", type=int, default=0, help="0이면 전체")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--reference", choices=["temp"], default="temp")
    parser.add_argument("--nfeatures", type=int, default=3000)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--ransac", type=float, default=3.0)
    parser.add_argument("--cycle-threshold", type=float, default=3.0,
                        help="양쪽 9×9 격자의 최대 왕복 오차 상한(px)")
    parser.add_argument("--local-grid", type=int, default=4, help="ECC grid size; 0 disables refinement")
    parser.add_argument("--local-max-shift", type=float, default=5., help="Maximum local ECC shift in pixels")
    parser.add_argument("--diff-threshold", type=int, default=127)
    parser.add_argument("--open-size", type=int, default=3)
    parser.add_argument("--min-area", type=int, default=20)
    parser.add_argument("--box-pad", type=int, default=8, help="후보 BBox 사방의 여백(px), 0이면 원래 크기")
    parser.add_argument("--merge-gap", type=int, default=4, help="조각 사이 병합 간격(px), 0이면 병합 안 함")
    parser.add_argument("--alignment-tolerance", type=int, default=1,
                        help="경계 정합 오차 허용 반경(px), 0이면 기존 absdiff만 사용")
    parser.add_argument("--nms-iou", type=float, default=.5, help="이 IoU를 초과하는 중복 후보 제거, 1이면 제거 안 함")
    parser.add_argument("--iou", type=float, default=.3, help="평가 BBox 매칭의 최소 IoU (기본 0.3)")
    parser.add_argument("--border-erode", type=int, default=3)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--aligned", type=Path,
                        help="기존 정합 결과 폴더를 사용해 결함 추출·평가만 실행 (수동 검토 후 재추출용)")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if (args.local_grid < 0 or not np.isfinite(args.local_max_shift) or args.local_max_shift <= 0
            or not 0 <= args.diff_threshold < 255 or args.open_size < 1 or args.open_size % 2 == 0
            or args.min_area < 1 or args.box_pad < 0 or args.merge_gap < 0
            or not 0 < args.nms_iou <= 1 or args.alignment_tolerance < 0 or args.border_erode < 0
            or not 0 < args.iou <= 1):
        parser.error("Invalid extraction or local refinement options")
    if (args.limit < 0 or args.nfeatures < 4 or args.threshold <= 0
            or not 0 < args.ratio < 1 or args.ransac <= 0 or args.cycle_threshold <= 0):
        parser.error("옵션 범위를 확인하세요")
    if args.out.exists():
        parser.error("출력 폴더가 이미 있습니다. --out으로 새 폴더 경로를 지정하세요")
    if args.aligned is not None:
        args.out = args.out / "defects"
        extract_dataset(args)
        return
    pipeline_out = args.out
    args.out = pipeline_out / "registration"
    paths = sorted((args.warped / "labels").glob("*.json"))
    try:
        paths = trainval_paths(paths, (args.data / "trainval.txt").read_text(encoding="utf-8-sig"))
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
                         selection_split="trainval", comparison_ids="|".join(p.stem for p in paths),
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
    best = min(rows, key=lambda r: (r["ok_over_10px"], -r["ok_under_3px"], r["failed"],
                                    sum(r[k] for k in ("cross_check", "bidirectional_ratio", "cycle_check"))))
    print(f"Selected variant: {best['variant']}")
    diagnose_main(args, best)
    defect_args = argparse.Namespace(**vars(args))
    defect_args.aligned = args.out
    defect_args.out = pipeline_out / "defects"
    extract_dataset(defect_args)


def diagnose(moving, reference, detector, args):
    cross, bidirectional, cycle = args.cross_check, args.bidirectional_ratio, args.cycle_check
    record = dict(status="failed", reason=None, error=None, keypoints_warped=None,
                  keypoints_reference=None, forward_ratio_matches=None, matches=None,
                  inliers=None, H=None, H_direction="warped_to_reference",
                  match_details=[])
    state = dict(km=[], kr=[], matches=[], inliers=None, matrix=None)
    try:
        cv2.setRNGSeed(0)
        km, dm = extract_features(moving, detector)
        state["km"] = km
        record["keypoints_warped"] = len(km)
        kr, dr = extract_features(reference, detector)
        state["kr"] = kr
        record["keypoints_reference"] = len(kr)
        if dm is None or dr is None:
            record["reason"] = "descriptor_missing"
            return record, state
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        forward = matcher.knnMatch(dm, dr, k=2)
        reverse = matcher.knnMatch(dr, dm, k=2)
        record["forward_ratio_matches"] = sum(len(p) == 2 and p[0].distance < args.ratio * p[1].distance
                                                for p in forward)
        matches = select_matches(forward, reverse, args.ratio, cross, bidirectional)
        state["matches"] = matches
        record["matches"] = len(matches)
        record["match_details"] = [dict(source=list(km[m.queryIdx].pt),
                                        reference=list(kr[m.trainIdx].pt), distance=float(m.distance),
                                        inlier=None) for m in matches]
        if len(matches) < 4:
            record["reason"] = "insufficient_matches"
            return record, state
        src = np.float32([km[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kr[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        cv2.setRNGSeed(0)
        matrix, mask = estimate(src, dst, "similarity", args.ransac)
        if mask is not None:
            state["inliers"] = mask.ravel().astype(bool)
            record["inliers"] = int(mask.sum())
            for detail, keep in zip(record["match_details"], state["inliers"]):
                detail["inlier"] = bool(keep)
        valid_matrix = (matrix is not None and np.isfinite(matrix).all()
                        and abs(matrix[2, 2]) >= 1e-12)
        if valid_matrix:
            state["matrix"] = matrix / matrix[2, 2]
            record["H"] = state["matrix"].tolist()
        # 기존 코드와 같은 순서로 실패 조건을 판정한다.
        if matrix is None:
            record["reason"] = "transform_not_estimated"
        elif mask is None:
            record["reason"] = "inlier_mask_missing"
        elif record["inliers"] < 4:
            record["reason"] = "insufficient_inliers"
        elif not valid_matrix:
            record["reason"] = "invalid_transform"
        else:
            # 기존 양방향 비교와 동일한 내점 수·분포·기하 기준을 적용한다.
            coverage = float(cv2.contourArea(cv2.convexHull(
                dst[state["inliers"]].reshape(-1, 2))) / reference.size)
            h, w = moving.shape
            corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]).reshape(-1, 1, 2)
            projected = cv2.perspectiveTransform(corners, state["matrix"])
            area_ratio = abs(cv2.contourArea(projected)) / reference.size
            geometry_ok = bool(np.isfinite(projected).all() and cv2.isContourConvex(projected)
                               and 0.5 < area_ratio < 2.0
                               and np.max(np.abs(projected)) < 2 * max(reference.shape))
            reasons = []
            if record["inliers"] < 10:
                reasons.append("low_inlier_count")
            if coverage < 0.1:
                reasons.append("low_inlier_coverage")
            if not geometry_ok:
                reasons.append("implausible_geometry")
            if cycle:
                try:
                    backward_matches = select_matches(reverse, forward, args.ratio, cross, bidirectional)
                    backward, *_ = fit_matches(backward_matches, kr, km, args.ransac)
                    error = cycle_error(state["matrix"], backward, moving.shape, reference.shape)
                    record["cycle_error_px"] = error if np.isfinite(error) else None
                    rejected = not np.isfinite(error) or error > args.cycle_threshold
                except (ValueError, cv2.error):
                    rejected = True
                if rejected:
                    reasons.append("cycle_rejected")
            record.update(status="review" if reasons else "ok",
                          reason="|".join(reasons) or None, review_reasons=reasons,
                          inlier_coverage=coverage, geometry_ok=geometry_ok,
                          area_ratio=float(area_ratio))
    except cv2.error as exc:
        record.update(reason="opencv_error", error=str(exc))
    return record, state


def save_images(folder, moving, reference, state):
    left = cv2.drawKeypoints(moving, state["km"], None, color=(0, 200, 0))
    right = cv2.drawKeypoints(reference, state["kr"], None, color=(0, 200, 0))
    height = max(left.shape[0], right.shape[0])
    canvas = np.zeros((height, left.shape[1] + right.shape[1], 3), np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    canvas[:right.shape[0], left.shape[1]:] = right
    imwrite(folder / "keypoints.png", canvas)
    files = ["keypoints.png"]
    if state["matches"]:
        preview = cv2.drawMatches(moving, state["km"], reference, state["kr"], [], None,
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        for i, match in enumerate(state["matches"]):
            p = tuple(int(round(v)) for v in state["km"][match.queryIdx].pt)
            qx, qy = state["kr"][match.trainIdx].pt
            q = (int(round(qx)) + moving.shape[1], int(round(qy)))
            color = (0, 255, 255) if state["inliers"] is None else (
                (0, 200, 0) if state["inliers"][i] else (0, 0, 255))
            cv2.line(preview, p, q, color, 1, cv2.LINE_AA)
            cv2.circle(preview, p, 3, color, 1)
            cv2.circle(preview, q, 3, color, 1)
        imwrite(folder / "matches.png", preview)
        files.append("matches.png")
    if state["matrix"] is not None:
        aligned = cv2.warpPerspective(moving, state["matrix"],
                                      (reference.shape[1], reference.shape[0]), borderValue=255)
        imwrite(folder / "aligned_global.png", aligned)
        aligned = state.get("aligned", aligned)
        valid = state.get("valid")
        if valid is not None:
            imwrite(folder / "valid_mask.png", valid)
            files.append("valid_mask.png")
        imwrite(folder / "aligned.png", aligned)
        imwrite(folder / "overlay.png", cv2.addWeighted(reference, .5, aligned, .5, 0))
        files.extend(["aligned_global.png", "aligned.png", "overlay.png"])
    return files


def diagnose_main(args, best):
    args.cross_check = best["cross_check"]
    args.bidirectional_ratio = best["bidirectional_ratio"]
    args.cycle_check = best["cycle_check"]
    paths = sorted((args.warped / "labels").glob("*.json"))
    if args.ids:
        paths = [p for p in paths if p.stem in args.ids]
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError("처리할 라벨이 없습니다")
    factory = getattr(getattr(cv2, "xfeatures2d", None), "AKAZE_create", None)
    if factory is None:
        raise ValueError("OpenCV 5 contrib의 xfeatures2d.AKAZE_create가 필요합니다")
    detector = factory(threshold=args.threshold, max_points=args.nfeatures)
    args.out.mkdir(parents=True, exist_ok=True)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(model="similarity", selection=best,
                  selection_rule="min ok_over_10px, max ok_under_3px, min failed, min enabled options",
                  python=platform.python_version(),
                  opencv=cv2.__version__, numpy=np.__version__, threads=cv2.getNumThreads())
    fields = ["id", "status", "reason", "keypoints_warped", "keypoints_reference",
              "alignment_status", "alignment_reason", "white_percent", "white_forced_ok",
              "forward_ratio_matches", "matches", "inliers", "inlier_coverage", "geometry_ok",
              "diagnosis_path", "error", "artifact_error"]
    counts = {}
    failed = 0
    review = 0
    review_counts = {}
    status_ids = {"ok": [], "failed": [], "review": []}
    with ExitStack() as stack:
        handles = {s: stack.enter_context((args.out / filename).open(
            "x", encoding="utf-8-sig", newline=""))
            for s, filename in [("ok", "successes.csv"), ("failed", "failures.csv"),
                                ("review", "reviews.csv")]}
        writers = {s: csv.DictWriter(h, fieldnames=fields, extrasaction="ignore") for s, h in handles.items()}
        for writer in writers.values():
            writer.writeheader()
        for index, path in enumerate(paths):
            moving = reference = state = None
            record = dict(id=path.stem, label_path=str(path.resolve()))
            try:
                label = json.loads(path.read_text(encoding="utf-8"))
                if label["H_direction"] != "test_to_warped":
                    raise ValueError("지원하지 않는 정답 H 방향")
                mp = args.warped / "images" / label["out_image"]
                rp = args.data / label[f"src_{args.reference}"]
                record.update(moving_path=str(mp.resolve()), reference_path=str(rp.resolve()))
                moving, reference = imread_gray(mp), imread_gray(rp)
                test_image = imread_gray(args.data / label["src_test"])
                diagnosis, state = diagnose(moving, reference, detector, args)
                record.update(diagnosis)
                if state["matrix"] is not None:
                    aligned = cv2.warpPerspective(moving, state["matrix"],
                        (reference.shape[1], reference.shape[0]), borderValue=255)
                    valid = cv2.warpPerspective(np.full_like(moving, 255), state["matrix"],
                        (reference.shape[1], reference.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
                    if args.local_grid:
                        aligned, valid, shifts = refine_local(reference, aligned, valid,
                            args.local_grid, args.local_max_shift)
                        record["local"] = local_summary(shifts)
                    state.update(aligned=aligned, valid=valid)
                apply_white_policy(record, test_image)
            except (OSError, ValueError, KeyError, cv2.error) as exc:
                record.update(status="failed", reason="input_error", error=str(exc))
            if record["status"] in ("ok", "failed", "review"):
                status_ids[record["status"]].append(path.stem)
                if record["status"] == "failed":
                    failed += 1
                    counts[record["reason"]] = counts.get(record["reason"], 0) + 1
                elif record["status"] == "review":
                    review += 1
                    for reason in record["review_reasons"]:
                        review_counts[reason] = review_counts.get(reason, 0) + 1
                folder = args.out / record["status"] / path.stem
                folder.mkdir(parents=True)
                record.update(config=config, artifacts=[], artifact_error=None,
                              diagnosis_path=str((folder / "diagnosis.json").resolve()))
                if state is not None:
                    try:
                        record["artifacts"] = save_images(folder, moving, reference, state)
                    except (OSError, cv2.error) as exc:
                        record["artifact_error"] = str(exc)
                (folder / "diagnosis.json").write_text(
                    json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
                writers[record["status"]].writerow(record)
                handles[record["status"]].flush()
            if (index + 1) % 50 == 0 or index + 1 == len(paths):
                print(f"[{index+1}/{len(paths)}] failed={failed}, review={review}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(dict(
        total=len(paths), failed=failed, review=review, ok=len(paths)-failed-review,
        not_failed=len(paths)-failed, reasons=counts, review_reasons=review_counts,
        selected_ids=[p.stem for p in paths], ok_ids=status_ids["ok"], failed_ids=status_ids["failed"],
        review_ids=status_ids["review"], config=config), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"성공 {len(status_ids['ok'])}, 실패 {failed}, review {review}/{len(paths)}건 저장: {args.out}")





def _blur(image):
    # 이진 영상은 기울기가 없어 ECC가 수렴하기 어렵다. 살짝 흐려 경계에 기울기를 만든다.
    return cv2.GaussianBlur(image.astype(np.float32) / 255.0, (0, 0), 2.0)

def refine_local(template, aligned, valid, grid=4, max_shift=5.0):
    """2단계 칸별 ECC 정합. (보정한 영상, 보정한 유효 영역, 칸별 이동량 grid×grid×2)를 돌려준다.

    칸마다 template(x) ≈ aligned(x + t)인 평행이동 t를 구한다. 배선이 거의 없는 칸, ECC가 실패한 칸,
    이동량이 max_shift를 넘는 칸은 움직이지 않는다(t = 0).
    """
    height, width = template.shape
    if grid < 1 or grid > min(height, width):
        raise ValueError("ECC grid must fit inside image dimensions")
    tile_h, tile_w = height // grid, width // grid
    shifts = np.zeros((grid, grid, 2), np.float32)
    blur_t, blur_a = _blur(template), _blur(aligned)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
    for gy in range(grid):
        for gx in range(grid):
            rows, cols = slice(gy * tile_h, (gy + 1) * tile_h), slice(gx * tile_w, (gx + 1) * tile_w)
            dark = (template[rows, cols] < 128).mean()
            if dark < 0.02 or dark > 0.98:
                continue
            warp = np.eye(2, 3, dtype=np.float32)
            try:
                _, warp = cv2.findTransformECC(blur_t[rows, cols], blur_a[rows, cols], warp,
                                               cv2.MOTION_TRANSLATION, criteria, None, 1)
            except cv2.error:
                continue
            if math.hypot(warp[0, 2], warp[1, 2]) <= max_shift:
                shifts[gy, gx] = warp[:, 2]
    # 칸 중심의 이동량을 선형 보간해 픽셀별 이동 지도로 만들고, 그 지도대로 다시 옮긴다.
    field = cv2.resize(shifts, (width, height), interpolation=cv2.INTER_LINEAR)
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    map_x, map_y = grid_x + field[..., 0], grid_y + field[..., 1]
    refined = cv2.remap(aligned, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    refined_valid = cv2.remap(valid, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    refined_valid = np.where(refined_valid == 255, 255, 0).astype(np.uint8)
    return refined, refined_valid, shifts

def local_summary(shifts):
    norms = np.linalg.norm(shifts, axis=2)
    return {"grid": int(shifts.shape[0]), "moved_tiles": int((norms > 0).sum()),
            "max_shift_px": round(float(norms.max()), 4),
            "shifts": np.round(shifts, 3).tolist()}

def read_gray(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"이미지를 읽지 못했습니다: {path}")
    return image


def write_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"PNG 저장 실패: {path}")
    encoded.tofile(str(path))


def approved(record, judgment):
    if judgment is not None:
        return judgment == "정합 양호"
    return record["status"] == "ok" and (
        record.get("white_forced_ok", False) or record.get("alignment_status", "ok") == "ok")


def load_defect_inputs(record, folder):
    template = read_gray(Path(record["reference_path"]))
    if record.get("white_forced_ok") and record.get("alignment_status") != "ok":
        label = json.loads(Path(record["label_path"]).read_text(encoding="utf-8-sig"))
        image_path = Path(record["config"]["data"]) / label["src_test"]
        aligned = read_gray(image_path)
        valid = np.full_like(aligned, 255)
        source = "original_test_white"
    else:
        matrix = np.asarray(record["H"], dtype=float)
        if (record.get("H_direction") != "warped_to_reference" or matrix.shape != (3, 3)
                or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12):
            raise ValueError("유효한 정합 변환이 없습니다")
        image_path = folder / "aligned.png"
        aligned = read_gray(image_path)
        valid = read_gray(folder / "valid_mask.png")
        source = "aligned"
    return template, aligned, valid, str(image_path.resolve()), source


def suppress_overlaps(candidates, iou_threshold):
    kept = []
    # 분류 신뢰도가 없으므로 실제 검출 픽셀 면적이 큰 후보를 우선한다.
    for candidate in sorted(candidates, key=lambda c: c["area_pixels"], reverse=True):
        a = candidate["bbox"]
        for previous in kept:
            b = previous["bbox"]
            intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
            union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
            if union > 0 and intersection / union > iou_threshold:
                break
        else:
            kept.append(candidate)
    for index, candidate in enumerate(kept):
        candidate["index"] = index
    return kept


def extract_candidates(template, aligned, valid, threshold, kernel_size, min_area,
            box_pad=8, merge_gap=4, nms_iou=.5, alignment_tolerance=1):
    if template.shape != aligned.shape or valid.shape != template.shape:
        raise ValueError("템플릿·정합 영상·유효 마스크의 크기가 다릅니다")
    diff = cv2.absdiff(template, aligned)
    diff[valid == 0] = 0
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    if alignment_tolerance:
        neighborhood = np.ones((2*alignment_tolerance+1, 2*alignment_tolerance+1), np.uint8)
        unmatched = []
        for source, target in ((template, aligned), (aligned, template)):
            low = cv2.erode(source, neighborhood).astype(np.int16)
            high = cv2.dilate(source, neighborhood).astype(np.int16)
            target = target.astype(np.int16)
            unmatched.append((target < low-threshold) | (target > high+threshold))
        # 양쪽 모두 주변에서 대응 밝기를 찾지 못한 차이만 남긴다.
        mask[~(unmatched[0] & unmatched[1])] = 0
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask[valid == 0] = 0
    # 팽창은 조각을 묶는 데만 사용하고 검출 면적·윤곽선은 원래 픽셀로 계산한다.
    grouped = cv2.dilate(mask, np.ones((merge_gap+1, merge_gap+1), np.uint8)) if merge_gap else mask
    grouped[valid == 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    candidates = []
    overlay = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
    for label in range(1, count):
        x, y, w, h = map(int, stats[label, :4])
        component = ((labels[y:y+h, x:x+w] == label) & (mask[y:y+h, x:x+w] > 0)).astype(np.uint8)
        ys, xs = np.nonzero(component)
        area = len(xs)
        if area < min_area:
            continue
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))
        centroid = [float(xs.mean()+x), float(ys.mean()+y)]
        dx, dy, w, h = cv2.boundingRect(component)
        x, y = x+dx, y+dy
        height, width = template.shape
        bbox = [max(0, x-box_pad), max(0, y-box_pad),
                min(width, x+w+box_pad), min(height, y+h+box_pad)]
        candidates.append(dict(index=len(candidates), bbox=bbox, bbox_tight=[x, y, x+w, y+h],
                               area_pixels=area, centroid=centroid,
                               contours=[c.reshape(-1, 2).tolist() for c in contours]))
    candidates = suppress_overlaps(candidates, nms_iou)
    for candidate in candidates:
        contours = [np.asarray(c, dtype=np.int32).reshape(-1, 1, 2) for c in candidate["contours"]]
        bbox = candidate["bbox"]
        cv2.drawContours(overlay, contours, -1, (0, 200, 255), 1)
        cv2.rectangle(overlay, (bbox[0], bbox[1]), (bbox[2]-1, bbox[3]-1), (0, 0, 255), 1)
    return diff, mask, overlay, candidates


def evaluate_boxes(predictions, truth, iou_threshold):
    pairs = []
    for i, a in enumerate(predictions):
        for j, b in enumerate(truth):
            intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            union = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - intersection
            overlap = intersection / union if union > 0 else 0
            if overlap >= iou_threshold:
                pairs.append((overlap, i, j))
    used_predictions, used_truth, matches = set(), set(), []
    for overlap, i, j in sorted(pairs, reverse=True):
        if i not in used_predictions and j not in used_truth:
            used_predictions.add(i)
            used_truth.add(j)
            matches.append(dict(candidate_index=i, gt_index=j, iou=overlap))
    tp = len(matches)
    return dict(**metrics(tp, len(predictions)-tp, len(truth)-tp), matches=matches)


def metrics(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn,
                precision=tp / (tp+fp) if tp+fp else None,
                recall=tp / (tp+fn) if tp+fn else None,
                f1=2*tp / (2*tp+fp+fn) if 2*tp+fp+fn else None)


def save_evaluation(records, output, iou_threshold):
    rows, excluded = [], []
    for result in records:
        if result["status"] != "processed":
            excluded.append(dict(id=result["id"], reason=result.get("error", "not processed")))
            continue
        try:
            diagnosis = json.loads(Path(result["diagnosis_path"]).read_text(encoding="utf-8-sig"))
            label = json.loads(Path(diagnosis["label_path"]).read_text(encoding="utf-8-sig"))
            data = Path(diagnosis["config"]["data"])
            gt_path = data / label["src_label"]
            truth = []
            for line in gt_path.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                values = list(map(int, line.split()))
                if len(values) != 5 or values[2] <= values[0] or values[3] <= values[1]:
                    raise ValueError(f"잘못된 정답 BBox: {line}")
                truth.append(values[:4])
            evaluation = evaluate_boxes([c["bbox"] for c in result["candidates"]], truth, iou_threshold)
            rows.append(dict(id=result["id"], gt_path=str(gt_path), gt_count=len(truth),
                             candidate_count=len(result["candidates"]), **evaluation))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            excluded.append(dict(id=result["id"], reason=f"evaluation_error: {exc}"))
    totals = metrics(*(sum(row[key] for row in rows) for key in ("tp", "fp", "fn")))
    report = dict(**totals, evaluated_images=len(rows), excluded_images=len(excluded),
                  iou_threshold=iou_threshold, matching="greedy IoU descending, one-to-one, class-agnostic",
                  aggregation="micro; skipped and invalid GT excluded; undefined metrics are null",
                  images=rows, excluded=excluded)
    with (output / "evaluation.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        fields = ["id", "gt_count", "candidate_count", "tp", "fp", "fn", "precision", "recall", "f1"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"평가 {len(rows)}장, 제외 {len(excluded)}장: {totals}")
    return report


def self_check():
    paths = [Path("train.json"), Path("test.json")]
    assert trainval_paths(paths, "group/train.jpg group/train.txt\n\n") == paths[:1]
    assert trainval_paths(paths, "") == []
    try:
        trainval_paths(paths, "invalid-row")
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed trainval row must fail")
    template = np.full((40, 40), 255, np.uint8)
    image = template.copy()
    image[10:16, 12:20] = 0
    image[:4, :4] = 0
    valid = np.full_like(image, 255)
    valid[:5] = 0
    _, mask, _, candidates = extract_candidates(template, image, valid, 127, 3, 20, box_pad=0, alignment_tolerance=0)
    assert len(candidates) == 1
    assert candidates[0]["bbox"] == [12, 10, 20, 16]
    assert candidates[0]["area_pixels"] == 48 and candidates[0]["contours"]
    padded = extract_candidates(template, image, valid, 127, 3, 20, box_pad=4, alignment_tolerance=0)[3][0]
    assert padded["bbox"] == [8, 6, 24, 20]
    assert padded["bbox_tight"] == candidates[0]["bbox"]
    assert padded["area_pixels"] == candidates[0]["area_pixels"]
    assert extract_candidates(template, image, valid, 127, 3, 20, box_pad=100, alignment_tolerance=0)[3][0]["bbox"] == [0, 0, 40, 40]
    fragments = template.copy()
    fragments[10:13, 10:13] = 0
    fragments[10:13, 15:18] = 0
    fragments[25:28, 25:28] = 0
    full_valid = np.full_like(template, 255)
    separate = extract_candidates(template, fragments, full_valid, 127, 1, 1, 0, 0, 1, alignment_tolerance=0)[3]
    merged = extract_candidates(template, fragments, full_valid, 127, 1, 1, 0, 2, 1, alignment_tolerance=0)[3]
    assert len(separate) == 3 and len(merged) == 2
    assert merged[0]["bbox_tight"] == [10, 10, 18, 13]
    assert merged[0]["area_pixels"] == 18
    assert merged[0]["centroid"] == [13.5, 11.0]
    assert len(merged[0]["contours"]) == 2
    assert np.array_equal(extract_candidates(template, fragments, full_valid, 127, 1, 1, 0, 2, 1, alignment_tolerance=0)[1],
                          extract_candidates(template, fragments, full_valid, 127, 1, 1, 0, 0, 1, alignment_tolerance=0)[1])
    overlapping = [dict(index=0, bbox=[0, 0, 10, 10], area_pixels=10),
                   dict(index=1, bbox=[1, 1, 11, 11], area_pixels=20),
                   dict(index=2, bbox=[20, 20, 30, 30], area_pixels=5)]
    reduced = suppress_overlaps(overlapping, .5)
    assert [c["area_pixels"] for c in reduced] == [20, 5]
    assert [c["index"] for c in reduced] == [0, 1]
    assert len(suppress_overlaps(overlapping, 1)) == 3
    assert suppress_overlaps([], .5) == []
    assert not mask[:5].any()
    assert not extract_candidates(template, image, valid, 127, 3, 49, alignment_tolerance=0)[3]
    assert approved(dict(status="review"), "정합 양호")
    assert not approved(dict(status="review"), None)
    assert not approved(dict(status="ok", alignment_status="failed"), None)
    assert approved(dict(status="ok", alignment_status="failed", white_forced_ok=True), None)
    assert approved(dict(status="ok", alignment_status="review", white_forced_ok=True), None)
    assert not approved(dict(status="ok"), "정합 불량")
    box = [0, 0, 10, 10]
    evaluation = evaluate_boxes([box, box, [20, 20, 30, 30]], [box, [40, 40, 50, 50]], .3)
    assert (evaluation["tp"], evaluation["fp"], evaluation["fn"]) == (1, 2, 1)
    assert evaluation["precision"] == 1/3 and evaluation["recall"] == .5
    assert evaluation["f1"] == .4
    assert evaluate_boxes([], [box], .3)["fn"] == 1
    assert evaluate_boxes([box], [], .3)["fp"] == 1
    assert evaluate_boxes([], [], .3)["f1"] is None
    assert evaluate_boxes([box], [[5, 0, 15, 10]], 1/3)["tp"] == 1
    reference = np.full((60, 60), 255, np.uint8)
    reference[10:50, 10:50] = 0
    shifted = np.full_like(reference, 255)
    shifted[10:50, 11:51] = 0
    valid = np.full_like(reference, 255)
    raw = extract_candidates(reference, shifted, valid, 127, 1, 1, alignment_tolerance=0)[1]
    tolerant = extract_candidates(reference, shifted, valid, 127, 1, 1, alignment_tolerance=1)[1]
    assert raw.any() and not tolerant.any()
    shifted[25:32, 25:32] = 255
    remaining = extract_candidates(reference, shifted, valid, 127, 1, 1, alignment_tolerance=1)[1]
    assert remaining[28, 28] == 255 and not remaining[:, 50].any()
    assert not extract_candidates(reference, reference, valid, 127, 1, 1)[1].any()
    reference = np.full((128, 128), 255, np.uint8)
    reference[10:110, 20:40] = 0
    reference[35:55, 10:115] = 0
    reference[80:105, 70:110] = 0
    shifted = cv2.warpAffine(reference, np.float32([[1, 0, 2], [0, 1, 1]]), (128, 128), borderValue=255)
    refined, refined_valid, shifts = refine_local(reference, shifted, np.full_like(reference, 255), 2, 5.)
    assert np.mean(cv2.absdiff(reference, refined)) < np.mean(cv2.absdiff(reference, shifted))
    assert refined_valid.shape == reference.shape and shifts.shape == (2, 2, 2)
    assert set(np.unique(refined_valid)) <= {0, 255}
    print("결함 후보·BBox·Contour·영역 제외·정합 승인 검증 통과 (파일 저장 없음)")



def extract_dataset(args):
    paths = sorted(args.aligned.glob("*/*/diagnosis.json"))
    ids = [path.parent.name for path in paths]
    if len(ids) != len(set(ids)):
        raise ValueError("동일 ID가 여러 상태 폴더에 있습니다")
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError("정합 진단 JSON이 없습니다")
    if args.out.exists():
        raise ValueError("결과 폴더가 이미 있습니다. --out으로 새 폴더를 지정하세요")
    reviews = {}
    review_path = args.aligned / "manual_reviews.csv"
    if review_path.exists():
        with review_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                reviews[(row["status"], row["id"])] = row["judgment"]
    args.out.mkdir(parents=True)
    records = []
    with (args.out / "candidates.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "index", "x1", "y1", "x2", "y2", "area_pixels"])
        writer.writeheader()
        for index, path in enumerate(paths):
            result = dict(id=path.parent.name, diagnosis_path=str(path.resolve()))
            try:
                record = json.loads(path.read_text(encoding="utf-8-sig"))
                if record["id"] != result["id"]:
                    raise ValueError("폴더 ID와 진단 ID가 다릅니다")
                judgment = reviews.get((record["status"], record["id"]))
                result.update(registration_status=record["status"], manual_judgment=judgment)
                if not approved(record, judgment):
                    raise ValueError("정합 실패 또는 미승인 정합 결과")
                if record.get("config", {}).get("reference") != "temp":
                    raise ValueError("템플릿(temp) 기준 정합만 지원합니다")
                template, aligned, valid, image_path, source = load_defect_inputs(record, path.parent)
                result.update(inspection_image_path=image_path, inspection_source=source)
                if args.border_erode:
                    size = 2 * args.border_erode + 1
                    valid = cv2.erode(valid, np.ones((size, size), np.uint8),
                                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
                if not valid.any():
                    raise ValueError("정합 영상에 비교 가능한 영역이 없습니다")
                diff, mask, overlay, candidates = extract_candidates(template, aligned, valid,
                    args.diff_threshold, args.open_size, args.min_area,
                    args.box_pad, args.merge_gap, args.nms_iou, args.alignment_tolerance)
                sample = args.out / result["id"]
                sample.mkdir()
                for name, image in [("diff", diff), ("mask", mask), ("overlay", overlay)]:
                    write_png(sample / f"{name}.png", image)
                result.update(status="processed", candidate_count=len(candidates), candidates=candidates)
                (sample / "candidates.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                for candidate in candidates:
                    x1, y1, x2, y2 = candidate["bbox"]
                    writer.writerow(dict(id=result["id"], index=candidate["index"],
                                         x1=x1, y1=y1, x2=x2, y2=y2, area_pixels=candidate["area_pixels"]))
                handle.flush()
            except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
                result.update(status="skipped", error=str(exc))
            records.append(result)
            print(f"[{index+1}/{len(paths)}] {result['id']}: {result['status']}")
    summary = dict(total=len(records), processed=sum(r["status"] == "processed" for r in records),
                   candidate_total=sum(r.get("candidate_count", 0) for r in records),
                   skipped=[r for r in records if r["status"] == "skipped"],
                   records=[{k: v for k, v in r.items() if k != "candidates"} for r in records],
                   options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    save_evaluation(records, args.out, args.iou)
    print(f"저장 완료: {args.out}")



if __name__ == "__main__":
    main()
