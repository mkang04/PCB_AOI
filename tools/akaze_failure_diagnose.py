"""양방향 ratio AKAZE 유사변환 실패 진단. 전체: --limit 0

기존 비교 코드의 판정 조건을 유지하고, 실패와 review를 CSV/JSON/PNG로 저장한다.
특징점 그림은 왼쪽=검사 입력, 오른쪽=템플릿이다.
매칭 그림에서 녹색=내점, 빨강=외점, 노랑=내점 판정 전이다.
실패한 변환의 overlay는 진단용이며 후속 검사에 사용하면 안 된다.
"""

import argparse
import csv
import json
import platform
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from akaze_register import estimate, extract
from akaze_similarity_compare import select_matches
from make_warped import DEFAULT_DATA, PROJECT_ROOT, imread_gray, imwrite


def diagnose(moving, reference, detector, args):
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
        matches = select_matches(forward, reverse, args.ratio, False, True)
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
        imwrite(folder / "overlay.png", cv2.addWeighted(reference, .5, aligned, .5, 0))
        files.append("overlay.png")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--warped", type=Path, default=PROJECT_ROOT / "dataset/warped_persp0")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs/akaze_failure_review_diagnose")
    parser.add_argument("--limit", type=int, default=30, help="0이면 전체 입력을 검사")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--reference", choices=["temp", "test"], default="temp")
    parser.add_argument("--threshold", type=float, default=.001)
    parser.add_argument("--ratio", type=float, default=.75)
    parser.add_argument("--nfeatures", type=int, default=3000)
    parser.add_argument("--ransac", type=float, default=3.)
    args = parser.parse_args()
    if (args.limit < 0 or args.nfeatures < 4 or not 0 < args.ratio < 1
            or not np.isfinite(args.threshold) or args.threshold <= 0
            or not np.isfinite(args.ransac) or args.ransac <= 0):
        parser.error("옵션 범위를 확인하세요")
    if args.out.exists():
        parser.error("출력 폴더가 이미 있습니다. --out으로 새 경로를 지정하세요")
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
    detector = factory(threshold=args.threshold, max_points=args.nfeatures)
    args.out.mkdir(parents=True)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(model="similarity", bidirectional_ratio=True, python=platform.python_version(),
                  opencv=cv2.__version__, numpy=np.__version__, threads=cv2.getNumThreads())
    fields = ["id", "status", "reason", "keypoints_warped", "keypoints_reference",
              "forward_ratio_matches", "matches", "inliers", "inlier_coverage", "geometry_ok",
              "diagnosis_path", "error", "artifact_error"]
    counts = {}
    failed = 0
    review = 0
    review_counts = {}
    with ExitStack() as stack:
        handles = {s: stack.enter_context((args.out / filename).open(
            "x", encoding="utf-8-sig", newline=""))
            for s, filename in [("failed", "failures.csv"), ("review", "reviews.csv")]}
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
                diagnosis, state = diagnose(moving, reference, detector, args)
                record.update(diagnosis)
            except (OSError, ValueError, KeyError, cv2.error) as exc:
                record.update(status="failed", reason="input_error", error=str(exc))
            if record["status"] in ("failed", "review"):
                if record["status"] == "failed":
                    failed += 1
                    counts[record["reason"]] = counts.get(record["reason"], 0) + 1
                else:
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
        selected_ids=[p.stem for p in paths], config=config), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"실패 {failed}, review {review}/{len(paths)}건 저장: {args.out}")


if __name__ == "__main__":
    main()
