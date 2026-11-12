"""AKAZE 유사변환의 매칭·왕복 검증 8개 조합을 비교한다.

전체 실행: python tools/akaze_similarity_compare.py --limit 0
기본 실행도 전체 데이터를 처리한다. 비교 후 최우수 조합의 실패·review를 저장한다.
출력: outputs/misaligned_registration_results/
comparison.csv, successes.csv, failures.csv, reviews.csv, summary.json 및 상태별 PNG·JSON.
원본 test의 밝기 128 이상 픽셀이 99.7%를 초과하면 정합 판정과 관계없이 ok로 저장한다.
선택: ok_over_10px 최소 → ok_under_3px 최대 → failed 최소 → 활성 옵션 최소.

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
import platform
from contextlib import ExitStack
import time
from pathlib import Path

import cv2
import numpy as np

from akaze_register import estimate, evaluate, extract
from make_warped import DEFAULT_DATA, PROJECT_ROOT, imread_gray, imwrite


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


def compare_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", action="store_true", help="Compatibility flag; diagnosis is always saved")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--warped", type=Path, default=PROJECT_ROOT / "dataset/warped_persp0")
    parser.add_argument("--out", type=Path,
                        default=PROJECT_ROOT / "outputs/misaligned_registration_results",
                        help="비교 및 실패·review 진단 결과를 저장할 새 폴더")
    parser.add_argument("--limit", type=int, default=0, help="0이면 전체")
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
        parser.error("출력 폴더가 이미 있습니다. --out으로 새 폴더 경로를 지정하세요")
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
            test_image = imread_gray(args.data / label["src_test"])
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


def diagnose(moving, reference, detector, args):
    cross, bidirectional, cycle = args.cross_check, args.bidirectional_ratio, args.cycle_check
    record = dict(status="failed", reason=None, error=None, keypoints_warped=None,
                  keypoints_reference=None, forward_ratio_matches=None, matches=None,
                  inliers=None, H=None, H_direction="warped_to_reference",
                  match_details=[])
    state = dict(km=[], kr=[], matches=[], inliers=None, matrix=None)
    try:
        cv2.setRNGSeed(0)
        km, dm = extract(moving, detector)
        state["km"] = km
        record["keypoints_warped"] = len(km)
        kr, dr = extract(reference, detector)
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
        imwrite(folder / "aligned.png", aligned)
        imwrite(folder / "overlay.png", cv2.addWeighted(reference, .5, aligned, .5, 0))
        files.extend(["aligned.png", "overlay.png"])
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



if __name__ == "__main__":
    compare_main()
