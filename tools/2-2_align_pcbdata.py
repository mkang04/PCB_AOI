"""DeepPCB PCBData의 test 영상을 temp(정상 템플릿)에 AKAZE + 유사 변환으로 다시 정합한다.

DeepPCB의 test와 temp는 template matching으로 맞춰져 있지만, 0.5px 안팎의 위치 차이가 남아 있다.
이진 영상에서는 이 작은 차이도 배선 테두리 전체를 차영상에 남겨 오탐을 늘린다.
이 스크립트는 원본 PCBData는 그대로 두고, 복사본 폴더에 정합된 test 영상을 만든다.

정합 방법: AKAZE 특징점 → 매칭(비율 검사 0.75 + 중복 제거) → RANSAC 3px 유사 변환.
특징점 추출과 변환 추정은 1-1_akaze_register.py의 extract(), estimate()를 그대로 쓴다.
정답 변환이 없으므로 격자 오차 평가는 하지 않는다.

매칭 방식(--match)
  guided (기본): 위치 제한 매칭. test 특징점의 짝을 temp의 같은 위치 근처(--radius, 기본 10px)에서만 찾는다.
                 원본은 이미 거의 맞춰져 있으므로, 직선 배선처럼 반복되는 패턴이 멀리 있는 다른 직선과
                 오매칭되는 것을 막는다. 비율 검사의 경쟁 후보도 근처 점으로 한정돼 맞는 짝이 덜 버려진다.
                 반경 안에 후보가 하나뿐이면 경쟁자가 없으므로 그 짝을 인정한다.
  global       : 기존 방식. 영상 전체에서 짝을 찾는다 (akaze_register.register()와 같은 결과).
  1500쌍 비교 결과는 docs/2-2_guided_matching_results.md 참고.

흰 바탕 영상은 정합을 생략한다(--white-skip, 기본 99.7%).
원본 test에서 흰색(밝기 --white-threshold 128 이상) 픽셀 비율이 기준 이상이면, 흰 바탕에 결함 점만 있는 영상이다.
맞출 배선이 거의 없고 결함이 뚜렷해 정합이 필요 없으므로 바로 통과(ok)로 보고 원본 test를 그대로 쓴다.
(흰색 기준은 tools/2-0_count_white_test_images.py와 같다.)

원본은 이미 거의 맞춰져 있으므로, 추정한 변환이 너무 크면(이동·회전·크기 한도 초과) 틀린 정합으로 보고
원본 test를 그대로 쓴다(applied = "identity"). 정합에 실패한 경우도 같다.

2단계 부분 정합(--local-grid, 기본 4 = 칸별 ECC 4×4, 0이면 끔)
  1단계(유사 변환)는 영상 전체를 한 번에 맞추므로, 평행선 묶음처럼 영상 일부만 2~5px 밀린 어긋남은 남는다.
  1단계 결과를 4×4칸으로 나눠 칸마다 ECC로 평행이동 하나를 구하고(최대 --local-max-shift 5px),
  칸 사이는 선형 보간으로 이어 붙여 픽셀별 이동 지도를 만든 뒤 다시 옮긴다.
  칸 하나에 평행이동 하나만 허용하므로, 칸보다 훨씬 작은 결함을 따라 움직여 지워 버리지 않는다.
  1단계를 적용하지 않은 쌍(원본 test 그대로)에도 같은 2단계를 적용한다.
  trainval 시험 결과는 docs/2-3_local_alignment_trainval.md 참고.

출력 (<out>/)
  <ID>/temp.jpg        원본 temp 복사본
  <ID>/test.jpg        원본 test 복사본
  <ID>/label.txt       원본 정답 라벨 복사본
  <ID>/aligned.png     temp에 맞춘 test (1단계 + 2단계, PNG, 무손실)
  <ID>/aligned_global.png  1단계(유사 변환)까지만 적용한 결과 (2단계 비교용)
  <ID>/valid_mask.png  aligned.png에서 실제 픽셀이 있는 영역 (흰색)
  <ID>.json            정합 결과 (변환 행렬, 이동·회전·크기, 내점 수, 판정, 칸별 이동량)
  summary.json         전체 요약

2-1_diff_candidates.py에서 사용:
  python tools/2-1_diff_candidates.py --source aligned --aligned dataset/PCBData_aligned

실행: python tools/2-2_align_pcbdata.py --limit 30
전체: python tools/2-2_align_pcbdata.py --limit 0
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np

import importlib
import sys

# 도구 파일 이름 앞에 번호(예: 0-1_)가 붙어 일반 import로는 불러올 수 없으므로, 파일 이름으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parent))
_akaze_register = importlib.import_module("1-1_akaze_register")
estimate, extract = _akaze_register.estimate, _akaze_register.extract
_label_quiz = importlib.import_module("0-2_label_quiz")
DEFAULT_DATA, PROJECT_ROOT, SPLITS, imread_gray, load_pairs = _label_quiz.DEFAULT_DATA, _label_quiz.PROJECT_ROOT, _label_quiz.SPLITS, _label_quiz.imread_gray, _label_quiz.load_pairs
_make_warped = importlib.import_module("0-1_make_warped")
imwrite = _make_warped.imwrite

DEFAULT_OUT = PROJECT_ROOT / "dataset" / "PCBData_aligned"


def create_akaze(threshold, max_points):
    # OpenCV 4.x는 cv2.AKAZE_create, 5.0부터는 cv2.xfeatures2d.AKAZE_create에 있다.
    factory = getattr(cv2, "AKAZE_create", None) or cv2.xfeatures2d.AKAZE_create
    return factory(threshold=threshold, max_points=max_points)


def find_matches(kp_test, desc_test, kp_temp, desc_temp, ratio, radius=None):
    """test → temp 특징점 짝을 찾는다. radius가 있으면 그 거리 안의 temp 특징점만 후보로 쓴다."""
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    if radius is None:
        neighbors = matcher.knnMatch(desc_test, desc_temp, k=2)
    else:
        # 두 특징점 사이 거리가 radius 이하인 조합만 1인 허용 표 (test 수 × temp 수)
        p_test = np.float32([k.pt for k in kp_test])
        p_temp = np.float32([k.pt for k in kp_temp])
        allowed = (np.linalg.norm(p_test[:, None] - p_temp[None], axis=2) <= radius).astype(np.uint8)
        neighbors = matcher.knnMatch(desc_test, desc_temp, k=2, mask=allowed)
    candidates = []
    for pair in neighbors:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            candidates.append(pair[0])
        elif len(pair) == 1 and radius is not None:
            # 반경 안에 후보가 하나뿐이면 경쟁자가 없으므로 인정한다.
            candidates.append(pair[0])
    # 여러 test 점이 같은 temp 점에 몰리면 가장 가까운 짝 하나만 남긴다.
    unique = {}
    for match in sorted(candidates, key=lambda match: match.distance):
        unique.setdefault(match.trainIdx, match)
    return list(unique.values())


def register_pcb(test, template, detector, ratio, ransac, radius=None):
    """test를 template에 유사 변환으로 맞춘다. 실패하면 ValueError. (변환 행렬, 지표)를 돌려준다."""
    kp_test, desc_test = extract(test, detector)
    kp_temp, desc_temp = extract(template, detector)
    result = {"keypoints_warped": len(kp_test), "keypoints_reference": len(kp_temp)}
    if desc_test is None or desc_temp is None:
        raise ValueError("특징점 기술자가 부족합니다")
    matches = find_matches(kp_test, desc_test, kp_temp, desc_temp, ratio, radius)
    result["matches"] = len(matches)
    if len(matches) < 4:
        raise ValueError(f"대응점 부족: {len(matches)}쌍")
    src = np.float32([kp_test[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp_temp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    matrix, mask = estimate(src, dst, "similarity", ransac)
    if matrix is None or mask is None or int(mask.sum()) < 4:
        raise ValueError("변환 추정 실패")
    if not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
        raise ValueError("유효하지 않은 변환 행렬")
    matrix /= matrix[2, 2]
    inliers = mask.ravel().astype(bool)
    errors = np.linalg.norm(cv2.perspectiveTransform(src, matrix) - dst, axis=2).ravel()
    coverage = cv2.contourArea(cv2.convexHull(dst[inliers].reshape(-1, 2))) / template.size
    result.update(model="similarity", H=matrix.tolist(), H_direction="warped_to_reference",
                  inliers=int(inliers.sum()), inlier_ratio=float(inliers.mean()),
                  inlier_reprojection_mean_px=float(errors[inliers].mean()), inlier_coverage=float(coverage))
    return matrix, result


def warp_global(test, matrix, shape):
    """1단계 변환을 적용한다. (정합 영상, 유효 영역 0/255)를 돌려준다."""
    size = (shape[1], shape[0])
    aligned = cv2.warpPerspective(test, matrix, size, borderValue=255)
    valid = cv2.warpPerspective(np.full(test.shape, 255, np.uint8), matrix, size, flags=cv2.INTER_NEAREST)
    return aligned, valid


def _blur(image):
    # 이진 영상은 기울기가 없어 ECC가 수렴하기 어렵다. 살짝 흐려 경계에 기울기를 만든다.
    return cv2.GaussianBlur(image.astype(np.float32) / 255.0, (0, 0), 2.0)


def refine_local(template, aligned, valid, grid=4, max_shift=5.0):
    """2단계 칸별 ECC 정합. (보정한 영상, 보정한 유효 영역, 칸별 이동량 grid×grid×2)를 돌려준다.

    칸마다 template(x) ≈ aligned(x + t)인 평행이동 t를 구한다. 배선이 거의 없는 칸, ECC가 실패한 칸,
    이동량이 max_shift를 넘는 칸은 움직이지 않는다(t = 0).
    """
    height, width = template.shape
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
    return refined, refined_valid, shifts


def local_summary(shifts):
    norms = np.linalg.norm(shifts, axis=2)
    return {"grid": int(shifts.shape[0]), "moved_tiles": int((norms > 0).sum()),
            "max_shift_px": round(float(norms.max()), 4),
            "shifts": np.round(shifts, 3).tolist()}


def decompose(matrix, shape):
    # 유사 변환 [[s·cosθ, -s·sinθ, tx], [s·sinθ, s·cosθ, ty]]에서 회전·크기를 꺼낸다.
    # tx, ty는 왼쪽 위 모서리 기준이라 작은 회전에도 커지므로, 이동량은 영상 위 점들이 실제로 움직인 거리로 잰다.
    height, width = shape
    a, b = matrix[0, 0], matrix[1, 0]
    points = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1],
                         [(width - 1) / 2, (height - 1) / 2]]).reshape(-1, 1, 2)
    moved = np.linalg.norm(cv2.perspectiveTransform(points, matrix) - points, axis=2).ravel()
    return {"tx": float(matrix[0, 2]), "ty": float(matrix[1, 2]),
            "angle_deg": math.degrees(math.atan2(b, a)), "scale": math.hypot(a, b),
            "center_shift_px": float(moved[4]), "max_corner_shift_px": float(moved[:4].max())}


def main():
    parser = argparse.ArgumentParser(description="PCBData test → temp 정합 (AKAZE + 유사 변환)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="원본 PCBData 폴더 (읽기만 함)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="정합 결과를 저장할 복사본 폴더")
    parser.add_argument("--split", choices=["test", "trainval", "all"], default="all")
    parser.add_argument("--limit", type=int, default=30, help="0이면 전체")
    parser.add_argument("--ids", nargs="*", help="특정 ID만 처리")
    parser.add_argument("--nfeatures", type=int, default=3000)
    parser.add_argument("--threshold", type=float, default=0.001, help="AKAZE 검출 임계값")
    parser.add_argument("--white-skip", type=float, default=99.7,
                        help="원본 test의 흰색 비율(%%)이 이 값 이상이면 정합을 생략하고 통과로 처리 (0이면 끔)")
    parser.add_argument("--white-threshold", type=int, default=128, help="이 밝기 이상을 흰색으로 봄")
    parser.add_argument("--match", choices=["guided", "global"], default="guided",
                        help="guided: 위치 제한 매칭 (기본) / global: 영상 전체에서 매칭 (기존)")
    parser.add_argument("--radius", type=float, default=10.0, help="위치 제한 매칭에서 짝을 찾는 반경 (px)")
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--ransac", type=float, default=3.0)
    # 원본은 이미 거의 맞춰져 있으므로 아래 한도를 넘는 변환은 틀린 정합으로 본다.
    # trainval에서 모서리 이동 20px 이하는 정합을 적용하면 오탐이 줄었고, 20px 초과는 오히려 늘었다.
    # 회전·크기 한도는 모서리 이동 한도가 함께 걸러주므로 보조용으로 넉넉하게 둔다.
    parser.add_argument("--max-shift", type=float, default=20.0, help="허용 이동: 네 모서리 중 가장 많이 움직인 거리 (px)")
    parser.add_argument("--max-angle", type=float, default=2.0, help="허용 회전 (도)")
    parser.add_argument("--max-scale", type=float, default=0.03, help="허용 크기 변화 (0.03 = ±3%%)")
    # trainval에서 칸별 ECC 4×4는 어떤 결함 종류의 Recall도 낮추지 않고 헛후보를 43% 줄였다.
    parser.add_argument("--local-grid", type=int, default=4, help="2단계 칸별 ECC 칸 수 (4 = 4×4, 0이면 끔)")
    parser.add_argument("--local-max-shift", type=float, default=5.0, help="2단계에서 칸마다 허용하는 최대 이동 (px)")
    args = parser.parse_args()
    if (args.limit < 0 or args.nfeatures < 4 or args.threshold <= 0 or not 0 < args.ratio < 1
            or args.ransac <= 0 or args.radius <= 0 or not 0 <= args.white_skip <= 100
            or not 0 <= args.white_threshold <= 255 or args.local_grid < 0 or args.local_max_shift <= 0
            or args.max_shift < 0 or args.max_angle < 0 or args.max_scale < 0):
        parser.error("옵션 범위를 확인하세요")
    if args.out.resolve() == args.data.resolve():
        parser.error("원본 폴더에 덮어쓸 수 없습니다. --out을 다른 폴더로 지정하세요")

    splits = SPLITS if args.split == "all" else (args.split,)
    pairs = sorted((pair for split in splits for pair in load_pairs(args.data, split)), key=lambda pair: pair[0])
    if args.ids:
        pairs = [pair for pair in pairs if pair[0] in args.ids]
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        parser.error("처리할 쌍이 없습니다")
    args.out.mkdir(parents=True, exist_ok=True)
    detector = create_akaze(args.threshold, args.nfeatures)

    records = []
    for index, (pid, temp_path, test_path, label_path) in enumerate(pairs):
        cv2.setRNGSeed(0)
        record = {"id": pid, "model": "similarity", "match": args.match,
                  "src_temp": str(temp_path), "src_test": str(test_path)}
        sample = args.out / pid
        sample.mkdir(exist_ok=True)
        # 원본은 읽기만 하고, 복사본을 만든다.
        shutil.copy2(temp_path, sample / "temp.jpg")
        shutil.copy2(test_path, sample / "test.jpg")
        shutil.copy2(label_path, sample / "label.txt")
        template = imread_gray(temp_path)
        test = imread_gray(test_path)
        matrix = None
        white_ratio = float((test >= args.white_threshold).mean() * 100)
        record["white_ratio"] = round(white_ratio, 4)
        if args.white_skip and white_ratio >= args.white_skip:
            # 흰 바탕에 결함 점만 있는 영상: 맞출 배선이 거의 없으므로 정합 없이 통과로 본다.
            record.update(status="ok", registration_skipped=True,
                          reason=f"흰 바탕 비율 {white_ratio:.2f}% (기준 {args.white_skip}% 이상): 정합 생략")
        else:
            matrix = run_registration(record, test, template, detector, args)
        # 믿을 수 있는 정합만 적용하고, 나머지(정합 생략 포함)는 원본 test를 그대로 쓴다.
        if record["status"] == "ok" and not record.get("registration_skipped"):
            record["applied"] = "similarity"
        else:
            matrix = np.eye(3)
            record["applied"] = "identity"
        aligned, valid = warp_global(test, matrix, template.shape)
        imwrite(sample / "aligned_global.png", aligned)
        if args.local_grid:
            aligned, valid, shifts = refine_local(template, aligned, valid, args.local_grid, args.local_max_shift)
            record["local"] = local_summary(shifts)
        imwrite(sample / "aligned.png", aligned)
        imwrite(sample / "valid_mask.png", valid)
        records.append(record)
        (args.out / f"{pid}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{index + 1}/{len(pairs)}] {pid}: {record['status']} ({record['applied']})")

    write_summary(records, args)


def run_registration(record, test, template, detector, args):
    """정합하고 판정을 record에 적는다. 구한 변환 행렬(실패면 None)을 돌려준다."""
    matrix = None
    try:
        radius = args.radius if args.match == "guided" else None
        matrix, metrics = register_pcb(test, template, detector, args.ratio, args.ransac, radius)
        record.update(metrics)
        params = decompose(matrix, template.shape)
        record["params"] = {key: round(value, 6) for key, value in params.items()}
        within = (params["max_corner_shift_px"] <= args.max_shift
                  and abs(params["angle_deg"]) <= args.max_angle
                  and abs(params["scale"] - 1) <= args.max_scale)
        reliable = metrics["inliers"] >= 10 and metrics["inlier_coverage"] >= 0.1
        record["status"] = "ok" if (within and reliable) else "review"
        if not within:
            record["reason"] = "변환이 허용 한도를 넘음"
        elif not reliable:
            record["reason"] = "내점 수 또는 분포 범위 부족"
    except ValueError as exc:
        record.update(status="failed", reason=str(exc))
    return matrix


def write_summary(records, args):
    applied = [r for r in records if r["applied"] == "similarity"]
    shifts = [r["params"]["center_shift_px"] for r in applied]
    summary = {
        "total": len(records),
        "ok": sum(r["status"] == "ok" for r in records),
        "review": sum(r["status"] == "review" for r in records),
        "failed": sum(r["status"] == "failed" for r in records),
        "applied_similarity": len(applied),
        "applied_identity": len(records) - len(applied),
        "registration_skipped_white": sum(bool(r.get("registration_skipped")) for r in records),
        "local_refined_pairs": sum(bool(r.get("local", {}).get("moved_tiles")) for r in records),
        "center_shift_median_px": float(np.median(shifts)) if shifts else None,
        "center_shift_max_px": float(max(shifts)) if shifts else None,
        "max_corner_shift_max_px": max((r["params"]["max_corner_shift_px"] for r in applied), default=None),
        "angle_abs_median_deg": float(np.median([abs(r["params"]["angle_deg"]) for r in applied])) if applied else None,
        "note": ("원본 PCBData는 수정하지 않음. ok가 아닌 쌍과 정합을 생략한 흰 바탕 쌍은 "
                 "원본 test를 그대로 aligned.png로 저장함."),
        "options": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "options"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
