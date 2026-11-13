"""틀어진 PCB의 ORB 특징점 추출·정합 및 정답 변환 기반 평가.

1-1_akaze_register.py의 구조와 정합·평가 절차를 유지하고 특징점 검출기를 ORB로 바꿨다.
실행: python tools/1-2_orb_model_register.py --limit 30
전체: python tools/1-2_orb_model_register.py --limit 0 --save-preview 10
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

import importlib
import sys

# 도구 파일 이름 앞에 번호(예: 0-1_)가 붙어 일반 import로는 불러올 수 없으므로, 파일 이름으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parent))
_make_warped = importlib.import_module("0-1_make_warped")
DEFAULT_DATA, PROJECT_ROOT, imread_gray, imwrite = (_make_warped.DEFAULT_DATA, _make_warped.PROJECT_ROOT,
                                                    _make_warped.imread_gray, _make_warped.imwrite)


def extract(image, detector):
    # 잘려 생긴 영상 테두리를 특징점으로 사용하는 것을 줄인다.
    mask = np.zeros(image.shape, np.uint8)
    mask[16:-16, 16:-16] = 255
    return detector.detectAndCompute(image, mask)


def estimate(src, dst, model, threshold):
    # 선택한 변환 모델을 RANSAC으로 추정하고 3x3 행렬로 맞춰 돌려준다.
    if model == "homography":
        return cv2.findHomography(src, dst, cv2.RANSAC, threshold)
    # affine: 회전·이동·크기·기울임(6자유도), similarity: 회전·이동·같은 비율 크기(4자유도)
    # confidence는 findHomography 기본값(0.995)에 맞춘다.
    fit = cv2.estimateAffine2D if model == "affine" else cv2.estimateAffinePartial2D
    matrix, mask = fit(src, dst, method=cv2.RANSAC, ransacReprojThreshold=threshold, confidence=0.995)
    if matrix is None:
        return None, None
    return np.vstack([matrix, [0, 0, 1]]), mask


def register(moving, reference, detector, ratio, threshold, model="homography"):
    kp_m, desc_m = extract(moving, detector)
    kp_r, desc_r = extract(reference, detector)
    result = {"keypoints_warped": len(kp_m), "keypoints_reference": len(kp_r)}
    if desc_m is None or desc_r is None:
        raise ValueError("특징점 기술자가 부족합니다")
    neighbors = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_m, desc_r, k=2)
    candidates = [pair[0] for pair in neighbors
                  if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
    # 여러 입력점이 같은 참조점에 대응하는 중복 매칭을 제거한다.
    unique = {}
    for match in sorted(candidates, key=lambda match: match.distance):
        unique.setdefault(match.trainIdx, match)
    matches = list(unique.values())
    result["matches"] = len(matches)
    if len(matches) < 4:
        raise ValueError(f"대응점 부족: {len(matches)}쌍")
    src = np.float32([kp_m[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp_r[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    matrix, mask = estimate(src, dst, model, threshold)
    if matrix is None or mask is None or int(mask.sum()) < 4:
        raise ValueError("변환 추정 실패")
    if not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
        raise ValueError("유효하지 않은 변환 행렬")
    matrix /= matrix[2, 2]
    inliers = mask.ravel().astype(bool)
    errors = np.linalg.norm(cv2.perspectiveTransform(src, matrix) - dst, axis=2).ravel()
    points = dst[inliers].reshape(-1, 2)
    coverage = cv2.contourArea(cv2.convexHull(points)) / reference.size
    result.update(model=model, H=matrix.tolist(), H_direction="warped_to_reference",
                  inliers=int(inliers.sum()), inlier_ratio=float(inliers.mean()),
                  inlier_reprojection_mean_px=float(errors[inliers].mean()),
                  inlier_coverage=float(coverage))
    return matrix, result, kp_m, kp_r, matches, inliers, desc_m, desc_r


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
    parser.add_argument("--warped", type=Path, default=PROJECT_ROOT / "dataset" / "warped_persp0",
                        help="틀어진 입력 데이터 폴더 (기본: 원근 변형 없는 dataset/warped_persp0)")
    parser.add_argument("--out", type=Path, default=None,
                        help="없으면 outputs/orb_model (homography) 또는 outputs/orb_model_<model>")
    parser.add_argument("--limit", type=int, default=30, help="0이면 전체")
    parser.add_argument("--ids", nargs="*", help="특정 ID만 처리")
    parser.add_argument("--reference", choices=["temp", "test"], default="temp",
                        help="temp: 실제 정상 템플릿, test: 생성 전 이미지로 알고리즘 검증")
    parser.add_argument("--nfeatures", type=int, default=3000)
    # ORB의 FAST 검출 임계값. 기존 ORB 스크립트와 같은 기본값을 사용한다.
    parser.add_argument("--fast-threshold", type=int, default=10)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--ransac", type=float, default=3.0)
    parser.add_argument("--model", choices=["homography", "affine", "similarity"], default="homography",
                        help="추정할 변환 모델 (평가·판정 절차는 모두 같다)")
    parser.add_argument("--save-preview", type=int, default=5)
    args = parser.parse_args()
    if args.limit < 0 or args.save_preview < 0 or args.nfeatures < 4 or args.fast_threshold < 0 or not 0 < args.ratio < 1 or args.ransac <= 0:
        parser.error("옵션 범위를 확인하세요")
    if args.out is None:
        suffix = "" if args.model == "homography" else f"_{args.model}"
        args.out = PROJECT_ROOT / "outputs" / f"orb_model{suffix}"
    paths = sorted((args.warped / "labels").glob("*.json"))
    if args.ids:
        paths = [path for path in paths if path.stem in args.ids]
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error("처리할 라벨이 없습니다")
    args.out.mkdir(parents=True, exist_ok=True)
    # ORB 기본 이진 기술자(WTA_K=2)는 위의 해밍 거리 매칭을 그대로 사용한다.
    detector = cv2.ORB_create(nfeatures=args.nfeatures, fastThreshold=args.fast_threshold)
    records = []
    for index, path in enumerate(paths):
        cv2.setRNGSeed(0)
        record = {"id": path.stem, "reference": args.reference}
        try:
            label = json.loads(path.read_text(encoding="utf-8"))
            if label["H_direction"] != "test_to_warped":
                raise ValueError("지원하지 않는 정답 H 방향")
            moving = imread_gray(args.warped / "images" / label["out_image"])
            reference = imread_gray(args.data / label[f"src_{args.reference}"])
            # 정합 시간: 두 영상의 특징점 추출 + 매칭 + 변환 추정 (파일 읽기·저장 제외, 실패도 포함)
            start = time.perf_counter()
            try:
                result = register(moving, reference, detector, args.ratio, args.ransac, args.model)
            finally:
                record["time_ms"] = (time.perf_counter() - start) * 1000
            matrix, metrics, kp_m, kp_r, matches, inliers, desc_m, desc_r = result
            record.update(metrics)
            record["grid_error_px"] = evaluate(matrix, label, reference.shape)
            # 낮은 내점 수·공간 분포는 검토 대상으로 표시한다.
            h, w = moving.shape
            corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)
            projected = cv2.perspectiveTransform(corners, matrix)
            area_ratio = abs(cv2.contourArea(projected)) / reference.size
            geometry_ok = bool(np.isfinite(projected).all() and cv2.isContourConvex(projected)
                               and 0.5 < area_ratio < 2.0
                               and np.max(np.abs(projected)) < 2 * max(reference.shape))
            record["geometry_ok"] = geometry_ok
            record["status"] = "ok" if (metrics["inliers"] >= 10 and metrics["inlier_coverage"] >= 0.1
                                                and geometry_ok) else "review"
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
    times = [r["time_ms"] for r in records if "time_ms" in r]
    summary = {"reference": args.reference, "total": len(records),
               "ok": sum(r["status"] == "ok" for r in records),
               "review": sum(r["status"] == "review" for r in records),
               "failed": sum(r["status"] == "failed" for r in records),
               "grid_error_median_px": float(np.median(errors)) if errors else None,
               "grid_error_max_px": max(errors) if errors else None,
               "grid_error_under_3px": sum(e < 3 for e in errors),
               "time_mean_ms": float(np.mean(times)) if times else None,
               "time_p95_ms": float(np.percentile(times, 95)) if times else None,
               "evaluation_note": "temp 기준 오차는 원본 test와 temp의 기존 정합 오차도 포함합니다.",
               "options": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
