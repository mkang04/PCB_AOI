"""저장된 최우수 조합으로 전체 정합과 칸별 ECC 미세 보정을 수행한다.

실행: python tools/3-2_akaze_registration.py
python tools/3-2_akaze_registration.py --split test
기존 comparison.csv 또는 정합 summary.json도 --selection으로 사용할 수 있다.
출력: outputs/akaze_inspection/registration_YYYYMMDD_HHMMSS_ffffff/ (한국 시각)
"""

import argparse
import csv
import importlib
import json
import math
import platform
from time import perf_counter
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from run_paths import create_run_directory

comparison = importlib.import_module("3-0_akaze_best")
PROJECT_ROOT, DEFAULT_DATA = comparison.PROJECT_ROOT, comparison.DEFAULT_DATA
imread_gray, imwrite = comparison.imread_gray, comparison.imwrite
estimate, extract_features = comparison.estimate, comparison.extract_features
select_matches, fit_matches = comparison.select_matches, comparison.fit_matches
cycle_error, apply_white_policy = comparison.cycle_error, comparison.apply_white_policy


def load_selection(path):
    flags = ("cross_check", "bidirectional_ratio", "cycle_check")
    def normalize(row):
        row = dict(row)
        for key in flags:
            value = row[key]
            if isinstance(value, str) and value.lower() in ("true", "false"):
                value = value.lower() == "true"
            if not isinstance(value, bool):
                raise ValueError(f"Invalid selection flag: {key}")
            row[key] = value
        for key in ("nfeatures", "ok_over_10px", "ok_under_3px", "failed"):
            if key in row:
                row[key] = int(row[key])
        for key in ("threshold", "ratio", "ransac", "cycle_threshold_px"):
            if key in row:
                row[key] = float(row[key])
        return row
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [normalize(row) for row in csv.DictReader(handle)]
        if not rows:
            raise ValueError("Comparison CSV is empty")
        return comparison.choose_best(rows)
    result = json.loads(path.read_text(encoding="utf-8-sig"))
    if "config" in result:
        config = result["config"]
        result = {**config, **config["selection"]}
    return normalize(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=PROJECT_ROOT / "outputs/akaze_inspection/comparison/best.json")
    parser.add_argument("--data", type=Path, help="Override the saved dataset location")
    parser.add_argument("--warped", type=Path, help="Override the saved warped-image location")
    parser.add_argument("--out", type=Path, help="저장 경로 접두사. 실행 날짜·시간을 붙여 새 폴더 생성")
    parser.add_argument("--split", choices=["all", "trainval", "test"], default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--local-grid", type=int, default=4)
    parser.add_argument("--local-max-shift", type=float, default=5.)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if (args.limit < 0 or args.local_grid < 0 or not np.isfinite(args.local_max_shift)
            or args.local_max_shift <= 0):
        parser.error("Invalid registration options")
    if args.out is None:
        suffix = "_test" if args.split == "test" else ""
        args.out = PROJECT_ROOT / f"outputs/akaze_inspection/registration{suffix}"
    try:
        best = load_selection(args.selection)
        args.nfeatures = best["nfeatures"]
        args.threshold = best["threshold"]
        args.ratio = best["ratio"]
        args.ransac = best["ransac"]
        args.cycle_threshold = best.get("cycle_threshold_px", best.get("cycle_threshold", 3.))
        args.reference = best.get("reference", "temp")
        if (args.reference != "temp" or args.nfeatures < 4 or not 0 < args.ratio < 1
                or any(not np.isfinite(v) or v <= 0 for v in (args.threshold, args.ransac, args.cycle_threshold))):
            raise ValueError("Invalid saved registration settings")
        args.data = args.data or Path(best.get("data", DEFAULT_DATA))
        args.warped = args.warped or Path(best.get("warped", PROJECT_ROOT / "dataset/warped_persp0"))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot load selection: {exc}")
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
    if args.split != "all":
        split_list = args.warped / f"{args.split}.txt"
        if not split_list.exists():
            split_list = args.data / f"{args.split}.txt"
        paths = comparison.trainval_paths(paths, split_list.read_text(encoding="utf-8-sig"))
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
    args.out, args.run_started_at = create_run_directory(args.out)
    args.run_id = args.out.name
    print(f"이번 정합 저장 경로: {args.out}", flush=True)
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
            "w", encoding="utf-8-sig", newline=""))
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
                started = perf_counter()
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
                record["processing_ms"] = (perf_counter() - started) * 1000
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
                folder.mkdir(parents=True, exist_ok=True)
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
    summary_path = args.out / "summary.json.tmp"
    summary_path.write_text(json.dumps(dict(
        total=len(paths), failed=failed, review=review, ok=len(paths)-failed-review,
        not_failed=len(paths)-failed, reasons=counts, review_reasons=review_counts,
        selected_ids=[p.stem for p in paths], ok_ids=status_ids["ok"], failed_ids=status_ids["failed"],
        review_ids=status_ids["review"], config=config), ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.replace(args.out / "summary.json")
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


def self_check():
    reference = np.full((128, 128), 255, np.uint8)
    reference[10:110, 20:40] = 0
    reference[35:55, 10:115] = 0
    reference[80:105, 70:110] = 0
    shifted = cv2.warpAffine(reference, np.float32([[1, 0, 2], [0, 1, 1]]), (128, 128), borderValue=255)
    refined, valid, shifts = refine_local(reference, shifted, np.full_like(reference, 255), 2, 5.)
    assert np.mean(cv2.absdiff(reference, refined)) < np.mean(cv2.absdiff(reference, shifted))
    assert shifts.shape == (2, 2, 2) and set(np.unique(valid)) <= {0, 255}
    print("Local ECC refinement: OK")


if __name__ == "__main__":
    main()
