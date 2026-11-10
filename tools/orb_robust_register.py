"""양방향 ORB 매칭과 공간·변환 검사를 적용하는 비교용 정합.

실행: python tools/orb_robust_register.py --model homography --limit 30
전체: python tools/orb_robust_register.py --model affine --limit 0
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from make_warped import DEFAULT_DATA, DEFAULT_OUT, PROJECT_ROOT, imread_gray, imwrite


def extract(image, detector):
    # 잘려 생긴 영상 테두리를 특징점으로 사용하는 것을 줄인다.
    mask = np.zeros(image.shape, np.uint8)
    mask[16:-16, 16:-16] = 255
    return detector.detectAndCompute(image, mask)


def register(moving, reference, detector, ratio, threshold, model):
    kp_m, desc_m = extract(moving, detector)
    kp_r, desc_r = extract(reference, detector)
    result = {"keypoints_warped": len(kp_m), "keypoints_reference": len(kp_r)}
    if desc_m is None or desc_r is None:
        raise ValueError("특징점 기술자가 부족합니다")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    neighbors = matcher.knnMatch(desc_m, desc_r, k=2)
    candidates = [pair[0] for pair in neighbors
                  if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
    reverse = matcher.knnMatch(desc_r, desc_m, k=2)
    reverse_pairs = {(pair[0].trainIdx, pair[0].queryIdx) for pair in reverse
                     if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance}
    matches = [m for m in candidates if (m.queryIdx, m.trainIdx) in reverse_pairs]
    result["forward_matches"] = len(candidates)
    result["matches"] = len(matches)
    if len(matches) < 4:
        raise ValueError(f"대응점 부족: {len(matches)}쌍")
    src = np.float32([kp_m[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp_r[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    if model == "homography":
        matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold)
    else:
        estimator = cv2.estimateAffinePartial2D if model == "similarity" else cv2.estimateAffine2D
        affine, mask = estimator(src, dst, method=cv2.RANSAC,
                             ransacReprojThreshold=threshold, maxIters=2000,
                             confidence=0.995, refineIters=10)
        matrix = None if affine is None else np.vstack([affine, [0.0, 0.0, 1.0]])
    if matrix is None or mask is None or int(mask.sum()) < 4:
        raise ValueError("변환 추정 실패")
    if not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
        raise ValueError("유효하지 않은 변환")
    matrix /= matrix[2, 2]
    inliers = mask.ravel().astype(bool)
    errors = np.linalg.norm(cv2.perspectiveTransform(src, matrix) - dst, axis=2).ravel()
    points = dst[inliers].reshape(-1, 2)
    coverage = cv2.contourArea(cv2.convexHull(points)) / reference.size
    result.update(H=matrix.tolist(), H_direction="warped_to_reference",
                  inliers=int(inliers.sum()), inlier_ratio=float(inliers.mean()),
                  inlier_reprojection_mean_px=float(errors[inliers].mean()),
                  inlier_coverage=float(coverage))
    return matrix, result, kp_m, kp_r, matches, inliers, desc_m, desc_r


def quality_checks(matrix, moving_shape, reference_shape, src, dst, metrics, args):
    """정답 H 없이 대응점 분포와 화면 전체의 변형을 검사한다."""
    def distribution(points, shape):
        h, w = shape
        points = points.reshape(-1, 2)
        coverage = float(cv2.contourArea(cv2.convexHull(points)) / (w * h))
        cells = np.clip((points / [w, h] * 3).astype(int), 0, 2)
        occupied = len(set(map(tuple, cells)))
        return coverage, occupied

    src_coverage, src_cells = distribution(src, moving_shape)
    dst_coverage, dst_cells = distribution(dst, reference_shape)
    h, w = moving_shape
    rh, rw = reference_shape
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, matrix)
    denominators = np.c_[corners[:, 0], np.ones(4)] @ matrix[2]
    displacement = float(np.max(np.linalg.norm(projected[:, 0] - corners[:, 0], axis=1)))
    area_ratio = float(cv2.contourArea(projected, oriented=True) / ((w-1)*(h-1)))
    edges = np.roll(projected[:, 0], -1, axis=0) - projected[:, 0]
    edge_scales = np.linalg.norm(edges, axis=1) / [w-1, h-1, w-1, h-1]
    reasons = []
    if metrics['inliers'] < args.min_inliers:
        reasons.append('insufficient_inliers')
    if metrics['inlier_ratio'] < args.min_inlier_ratio:
        reasons.append('low_inlier_ratio')
    if min(src_coverage, dst_coverage) < args.min_coverage or min(src_cells, dst_cells) < args.min_cells:
        reasons.append('localized_inliers')
    geometry_ok = bool(np.isfinite(projected).all() and np.all(denominators > 1e-6)
                       and cv2.isContourConvex(projected) and 0.7 < area_ratio < 1.4
                       and np.all(edge_scales > 0.75) and np.all(edge_scales < 1.3)
                       and displacement <= args.max_corner_shift)
    if not geometry_ok:
        reasons.append('implausible_transform')
    return dict(geometry_ok=geometry_ok, review_reasons=reasons,
                source_coverage=src_coverage, reference_coverage=dst_coverage,
                source_grid_cells=src_cells, reference_grid_cells=dst_cells,
                max_corner_shift_px=displacement, area_ratio=area_ratio,
                status='review' if reasons else 'ok')


def evaluate(matrix, label, shape):
    # 정답 H(test→warped)로 격자점을 이동한 뒤 추정 H로 복원해 오차를 구한다.
    height, width = shape
    grid = np.float32([(x, y) for y in np.linspace(0, height - 1, 9)
                       for x in np.linspace(0, width - 1, 9)]).reshape(-1, 1, 2)
    forward = np.asarray(label["H"], dtype=np.float64)
    warped = cv2.perspectiveTransform(grid, forward)
    p = warped[:, 0]
    visible = (p[:, 0] >= 0) & (p[:, 0] < width) & (p[:, 1] >= 0) & (p[:, 1] < height)
    if not visible.any():
        return None
    recovered = cv2.perspectiveTransform(warped[visible], matrix)
    return float(np.linalg.norm(recovered - grid[visible], axis=2).mean())


def main():
    parser = argparse.ArgumentParser(description="ORB 기반 PCB 정합")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--warped", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", choices=["homography", "similarity", "affine"], default="homography")
    parser.add_argument("--out", type=Path, help="모델·참조별 결과 폴더를 저장할 상위 경로")
    parser.add_argument("--limit", type=int, default=30, help="0이면 전체")
    parser.add_argument("--ids", nargs="*", help="특정 ID만 처리")
    parser.add_argument("--reference", choices=["temp", "test"], default="temp",
                        help="temp: 실제 정상 템플릿, test: 생성 전 이미지로 알고리즘 검증")
    parser.add_argument("--nfeatures", type=int, default=3000)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--ransac", type=float, default=3.0)
    parser.add_argument("--save-preview", type=int, default=5)
    parser.add_argument("--min-inliers", type=int, default=10)
    parser.add_argument("--min-inlier-ratio", type=float, default=0.4)
    parser.add_argument("--min-coverage", type=float, default=0.1)
    parser.add_argument("--min-cells", type=int, default=4, help="3×3 격자에서 필요한 점유 칸 수")
    parser.add_argument("--max-corner-shift", type=float, default=120.0,
                        help="생성 조건에 맞춘 모서리의 최대 이동량(px)")
    args = parser.parse_args()
    # 기존 결과를 덮어쓰지 않고 모델과 참조별로 분리한다.
    base_out = args.out if args.out is not None else PROJECT_ROOT / "outputs" / "orb_robust"
    args.out = base_out / f"{args.model}_{args.reference}"
    if args.out.exists():
        parser.error(f"출력 폴더가 이미 있습니다. 새 --out 경로를 지정하세요: {args.out}")
    if args.limit < 0 or args.save_preview < 0 or args.nfeatures < 4 or not 0 < args.ratio < 1 or args.ransac <= 0:
        parser.error("옵션 범위를 확인하세요")
    if (args.min_inliers < 4 or not 0 <= args.min_inlier_ratio <= 1
            or not 0 <= args.min_coverage <= 1 or not 1 <= args.min_cells <= 9
            or args.max_corner_shift <= 0):
        parser.error("품질 검사 옵션 범위를 확인하세요")
    paths = sorted((args.warped / "labels").glob("*.json"))
    if args.ids:
        paths = [path for path in paths if path.stem in args.ids]
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error("처리할 라벨이 없습니다")
    args.out.mkdir(parents=True, exist_ok=True)
    detector = cv2.ORB_create(nfeatures=args.nfeatures, fastThreshold=10)
    records = []
    for index, path in enumerate(paths):
        cv2.setRNGSeed(0)
        record = {"id": path.stem, "reference": args.reference, "model": args.model}
        try:
            label = json.loads(path.read_text(encoding="utf-8"))
            if label["H_direction"] != "test_to_warped":
                raise ValueError("지원하지 않는 정답 H 방향")
            moving = imread_gray(args.warped / "images" / label["out_image"])
            reference = imread_gray(args.data / label[f"src_{args.reference}"])
            matrix, metrics, kp_m, kp_r, matches, inliers, desc_m, desc_r = register(
                moving, reference, detector, args.ratio, args.ransac, args.model)
            record.update(metrics)
            record["grid_error_px"] = evaluate(matrix, label, reference.shape)
            # 정답 오차는 평가에만 사용하고 품질 판정은 영상의 대응점으로 한다.
            src_inliers = np.float32([kp_m[m.queryIdx].pt for m, keep in zip(matches, inliers) if keep])
            dst_inliers = np.float32([kp_r[m.trainIdx].pt for m, keep in zip(matches, inliers) if keep])
            record.update(quality_checks(matrix, moving.shape, reference.shape,
                                         src_inliers, dst_inliers, metrics, args))
            sample = args.out / path.stem
            sample.mkdir(exist_ok=True)
            np.savez_compressed(sample / "features.npz",
                                warped_points=np.float32([k.pt for k in kp_m]),
                                reference_points=np.float32([k.pt for k in kp_r]),
                                warped_descriptors=desc_m, reference_descriptors=desc_r,
                                matched_indices=np.int32([(m.queryIdx, m.trainIdx) for m in matches]),
                                inliers=inliers)
            aligned = cv2.warpPerspective(moving, matrix, (reference.shape[1], reference.shape[0]), borderValue=255)
            imwrite(sample / "aligned.png", aligned)
            # 경계 밖 픽셀을 후속 차영상 검사에서 제외할 수 있게 함께 저장한다.
            valid = cv2.warpPerspective(np.full(moving.shape, 255, np.uint8), matrix,
                                       (reference.shape[1], reference.shape[0]), flags=cv2.INTER_NEAREST)
            imwrite(sample / "valid_mask.png", valid)
            if index < args.save_preview:
                imwrite(sample / "keypoints.png", cv2.drawKeypoints(moving, kp_m, None, color=(0, 180, 0)))
                preview = cv2.drawMatches(moving, kp_m, reference, kp_r, matches, None,
                                         matchesMask=inliers.astype(int).tolist(),
                                         flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
                imwrite(sample / "matches.png", preview)
                imwrite(sample / "overlay.png", cv2.addWeighted(reference, 0.5, aligned, 0.5, 0))
        except (ValueError, KeyError, OSError, cv2.error) as exc:
            record.update(status="failed", error=str(exc))
        records.append(record)
        (args.out / f"{path.stem}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{index + 1}/{len(paths)}] {path.stem}: {record['status']}")
    errors = [r["grid_error_px"] for r in records if r.get("grid_error_px") is not None]
    summary = {"model": args.model, "reference": args.reference, "total": len(records),
               "ok": sum(r["status"] == "ok" for r in records),
               "review": sum(r["status"] == "review" for r in records),
               "failed": sum(r["status"] == "failed" for r in records),
               "grid_error_median_px": float(np.median(errors)) if errors else None,
               "grid_error_max_px": max(errors) if errors else None,
               "grid_error_under_3px": sum(e < 3 for e in errors),
               "accepted_under_3px": sum(r['status'] == 'ok' and r.get('grid_error_px', float('inf')) < 3 for r in records),
               "accepted_over_10px": sum(r['status'] == 'ok' and r.get('grid_error_px', 0) > 10 for r in records),
               "evaluation_note": ("temp 기준 오차는 원본 test와 temp의 기존 정합 오차도 포함합니다."
                                   if args.reference == "temp" else "생성 전 test 좌표로 복원한 오차입니다."),
               "model_note": "품질 판정은 정답 H를 사용하지 않습니다. 아핀·유사 변환에는 원근 근사 오차가 남을 수 있습니다.",
               "failed_ids": [r["id"] for r in records if r["status"] == "failed"],
               "review_ids": [r["id"] for r in records if r["status"] == "review"],
               "options": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
