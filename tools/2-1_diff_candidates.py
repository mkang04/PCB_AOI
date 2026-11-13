"""차영상 기반 결함 후보 추출과 Recall/Precision 평가 (PNG + JSON 저장).

0-2_label_quiz.py의 차영상 방식(cv2.absdiff(템플릿, 테스트))과 데이터·정답 읽기 함수를 그대로 쓴다.

처리 순서
  1. absdiff   : |템플릿 - 검사 영상|
  2. Threshold : 차이가 --diff-threshold보다 큰 픽셀만 남김 (정합으로 생긴 빈 테두리는 제외)
  3. Morphology: 열림 연산으로 정합 오차 때문에 배선 테두리에 생긴 얇은 잔선 제거
     경계 무시 : 템플릿 배선 경계 --edge-ignore px(기본 1) 안의 차이를 지우고 열림 연산을 한 번 더 함
  4. BBox 추출 : 연결 요소(붙어 있는 픽셀 덩어리) 하나 = 결함 후보 하나.
                 면적이 --min-area보다 작으면 버리고, 박스를 --box-pad만큼 넓힌다.
  5. 평가      : 후보 박스와 정답 박스를 IoU가 큰 순서로 1:1 짝짓기 (IoU >= --iou 이면 짝).
                 Recall = TP / 정답 수, Precision = TP / 후보 수. 결함 종류는 비교하지 않는다.

입력(--source)
  original : DeepPCB PCBData의 원본 test 영상을 템플릿과 그대로 비교 (기본)
  aligned  : 틀어진 영상을 정합한 결과(aligned.png, valid_mask.png)를 템플릿과 비교
             정합에 실패한 쌍은 후보 0개로 보고, 그 쌍의 정답은 모두 놓친 것(FN)으로 센다.

출력 (<out>/<ID>/)
  diff.png        차영상 (유효 영역만)
  mask.png        Morphology와 경계 무시까지 마친 이진 마스크 (흰색 = 결함 픽셀)
  edge_mask.png   무시한 배선 경계 영역 (흰색). --source aligned면 정합 복사본 폴더에도 저장
  overlay.png     검사 영상 위에 후보 박스와 정답 박스를 그린 그림
                  (빨강 = 구리 남음 후보, 파랑 = 구리 빠짐 후보, 초록 = 짝지어진 정답, 노랑 = 놓친 정답)
  candidates.json 후보 목록, 정답 목록, 짝짓기 결과, TP/FP/FN
  <out>/summary.json 전체 Recall / Precision / F1

박스를 넓히는 폭(--box-pad 8)은 trainval 1000쌍에서 F1이 더 오르지 않기 시작하는 값으로 정했다.
(original, aligned 두 입력 모두 8px부터 F1이 거의 오르지 않았다.)
파라미터는 trainval에서 정하고, test 500쌍은 최종 평가에만 쓴다.

실행: python tools/2-1_diff_candidates.py              (test 500쌍 평가)
조정: python tools/2-1_diff_candidates.py --split trainval
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import importlib
import sys

# 도구 파일 이름 앞에 번호(예: 0-1_)가 붙어 일반 import로는 불러올 수 없으므로, 파일 이름으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parent))
_label_quiz = importlib.import_module("0-2_label_quiz")
CLASSES, DEFAULT_DATA, PROJECT_ROOT, SPLITS, imread_gray, iou, load_gt, load_pairs = _label_quiz.CLASSES, _label_quiz.DEFAULT_DATA, _label_quiz.PROJECT_ROOT, _label_quiz.SPLITS, _label_quiz.imread_gray, _label_quiz.iou, _label_quiz.load_gt, _label_quiz.load_pairs
_make_warped = importlib.import_module("0-1_make_warped")
imwrite = _make_warped.imwrite

DEFAULT_ALIGNED = PROJECT_ROOT / "outputs" / "akaze_persp0_similarity"
CLASS_NAMES = {c["id"]: c["name"] for c in CLASSES}
# 박스 색 (BGR)
COLOR_EXTRA = (0, 0, 255)
COLOR_MISSING = (255, 120, 0)
COLOR_GT_HIT = (0, 170, 0)
COLOR_GT_MISS = (0, 200, 255)


def make_mask(template, image, valid, diff_threshold, open_size):
    """absdiff → Threshold → Morphology. (차영상, 이진 마스크 0/255)를 돌려준다."""
    diff = cv2.absdiff(template, image)
    diff[valid == 0] = 0
    mask = np.where(diff > diff_threshold, 255, 0).astype(np.uint8)
    if open_size > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_size, open_size), np.uint8))
    return diff, mask


def edge_band(template, width):
    """템플릿 배선(검은 구리) 경계를 따라 안팎으로 width 픽셀 폭의 띠를 만든다 (0/255)."""
    copper = (template < 128).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    return cv2.morphologyEx(copper, cv2.MORPH_GRADIENT, kernel) * 255


def ignore_edges(mask, template, width, open_size):
    """정합 오차로 배선 경계에 생기는 얇은 차이를 지운다. (지운 뒤 마스크, 경계 띠)를 돌려준다."""
    band = edge_band(template, width)
    mask = mask.copy()
    mask[band > 0] = 0
    # 경계를 지우고 남은 가는 조각을 한 번 더 정리한다.
    if open_size > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_size, open_size), np.uint8))
    return mask, band


def extract_boxes(mask, template, image, diff, min_area, box_pad):
    """연결 요소로 결함 후보 BBox를 뽑는다."""
    height, width = mask.shape
    count, labels, stats, centroids = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    candidates = []
    for k in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area < min_area:
            continue
        region = labels == k
        # DeepPCB는 검은색(0) = 구리. 검사 영상이 템플릿보다 어두우면 구리가 남은 것이다.
        darker = float(image[region].mean()) < float(template[region].mean())
        candidates.append({
            "index": len(candidates),
            # 정답 박스는 결함 주변을 여유 있게 감싸므로, 평가용 박스는 넓혀서 쓴다.
            "box": [max(0, x - box_pad), max(0, y - box_pad), min(width, x + w + box_pad), min(height, y + h + box_pad)],
            "box_tight": [x, y, x + w, y + h],
            "area": area,
            "centroid": [round(float(centroids[k][0]), 1), round(float(centroids[k][1]), 1)],
            # extra: 구리 남음(short·spur·copper 계열), missing: 구리 빠짐(open·mousebite·pin-hole 계열)
            "polarity": "extra" if darker else "missing",
            "mean_diff": round(float(diff[region].mean()), 1),
        })
    return candidates


def match(candidates, gt, iou_thr):
    """IoU가 큰 쌍부터 1:1로 짝을 짓는다 (label_quiz.grade와 같은 방식, 종류는 비교하지 않음)."""
    pairs = sorted(((iou(c["box"], g["box"]), i, j) for i, c in enumerate(candidates) for j, g in enumerate(gt)),
                   reverse=True)
    cand_match, gt_match = {}, {}
    for value, i, j in pairs:
        if value < iou_thr:
            break
        if i in cand_match or j in gt_match:
            continue
        cand_match[i] = (j, value)
        gt_match[j] = (i, value)
    for i, cand in enumerate(candidates):
        j, value = cand_match.get(i, (None, 0.0))
        cand["matched_gt"] = j
        cand["iou"] = round(value, 3)
    gt_out = [{"index": j, "box": list(g["box"]), "class": CLASS_NAMES.get(g["cls"]),
               "matched_candidate": gt_match[j][0] if j in gt_match else None,
               "iou": round(gt_match[j][1], 3) if j in gt_match else 0.0}
              for j, g in enumerate(gt)]
    tp = len(gt_match)
    return gt_out, {"tp": tp, "fp": len(candidates) - tp, "fn": len(gt) - tp}


def draw_overlay(image, candidates, gt_out):
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for g in gt_out:
        x1, y1, x2, y2 = g["box"]
        color = COLOR_GT_HIT if g["matched_candidate"] is not None else COLOR_GT_MISS
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
    for c in candidates:
        x1, y1, x2, y2 = c["box"]
        color = COLOR_EXTRA if c["polarity"] == "extra" else COLOR_MISSING
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    return canvas


def scores(tp, fp, fn):
    recall = tp / (tp + fn) if tp + fn else None
    precision = tp / (tp + fp) if tp + fp else None
    f1 = 2 * precision * recall / (precision + recall) if recall and precision else 0.0
    return {"recall": round(recall, 4) if recall is not None else None,
            "precision": round(precision, 4) if precision is not None else None,
            "f1": round(f1, 4)}


def main():
    parser = argparse.ArgumentParser(description="차영상 기반 결함 후보 추출과 Recall/Precision 평가")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="PCBData 폴더")
    parser.add_argument("--split", choices=["test", "trainval", "all"], default="test",
                        help="test: 최종 평가 500쌍 / trainval: 파라미터 조정 1000쌍 / all: 1500쌍")
    parser.add_argument("--source", choices=["original", "aligned"], default="original",
                        help="original: PCBData 원본 test와 비교 / aligned: 정합 결과와 비교")
    parser.add_argument("--aligned", type=Path, default=DEFAULT_ALIGNED,
                        help="정합 결과 폴더 (기본: AKAZE 유사 변환, 원근 없음)")
    parser.add_argument("--out", type=Path, default=None,
                        help="없으면 outputs/diff_candidates_<split> (original이면 diff_candidates_original_<split>)")
    parser.add_argument("--limit", type=int, default=0, help="앞에서 N쌍만 처리 (0이면 전체)")
    parser.add_argument("--ids", nargs="*", help="특정 ID만 처리")
    parser.add_argument("--diff-threshold", type=int, default=127, help="이 값보다 차이가 크면 결함 픽셀")
    parser.add_argument("--open", type=int, default=3, help="열림 연산 커널 크기 (1이면 생략)")
    parser.add_argument("--border-erode", type=int, default=3,
                        help="정합 경계에서 생기는 잡음을 피하려고 유효 영역을 안쪽으로 줄이는 픽셀 수")
    # trainval에서 1px은 오탐을 3분의 1로 줄이고 Recall은 2.5%p만 낮췄다. 2px부터는 open·mousebite를 많이 놓친다.
    parser.add_argument("--edge-ignore", type=int, default=1,
                        help="템플릿 배선 경계에서 무시할 폭 (px, 0이면 무시하지 않음)")
    parser.add_argument("--min-area", type=int, default=20, help="이보다 작은 후보는 버림 (픽셀 수)")
    parser.add_argument("--box-pad", type=int, default=8, help="후보 박스를 사방으로 넓히는 픽셀 수")
    parser.add_argument("--iou", type=float, default=0.3, help="후보와 정답을 짝짓는 최소 IoU")
    args = parser.parse_args()
    if (args.limit < 0 or not 0 <= args.diff_threshold < 255 or args.open < 1 or args.min_area < 1
            or args.border_erode < 0 or args.edge_ignore < 0 or args.box_pad < 0 or not 0 < args.iou <= 1):
        parser.error("옵션 범위를 확인하세요")
    if args.out is None:
        prefix = "diff_candidates" if args.source == "aligned" else "diff_candidates_original"
        args.out = PROJECT_ROOT / "outputs" / f"{prefix}_{args.split}"

    splits = SPLITS if args.split == "all" else (args.split,)
    pairs = sorted((pair for split in splits for pair in load_pairs(args.data, split)), key=lambda pair: pair[0])
    if args.ids:
        pairs = [pair for pair in pairs if pair[0] in args.ids]
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        parser.error("처리할 쌍이 없습니다")
    args.out.mkdir(parents=True, exist_ok=True)

    records = []
    for index, (pid, temp_path, test_path, label_path) in enumerate(pairs):
        gt = load_gt(label_path)
        record = {"id": pid, "source": args.source, "gt_count": len(gt)}
        try:
            template = imread_gray(temp_path)
            if args.source == "aligned":
                reg_json = args.aligned / f"{pid}.json"
                reg = json.loads(reg_json.read_text(encoding="utf-8")) if reg_json.exists() else {}
                record["registration_status"] = reg.get("status", "missing")
                # 정합 실패로 aligned.png가 없는 쌍만 건너뛴다. (2-2_align_pcbdata.py는 실패해도 원본 test를 저장함)
                if not (args.aligned / pid / "aligned.png").exists():
                    raise ValueError("정합 결과가 없습니다 (정합 실패)")
                image = imread_gray(args.aligned / pid / "aligned.png")
                valid = imread_gray(args.aligned / pid / "valid_mask.png")
            else:
                image = imread_gray(test_path)
                valid = np.full(template.shape, 255, np.uint8)
            if image is None or template is None or valid is None or image.shape != template.shape:
                raise ValueError("영상을 읽지 못했거나 크기가 다릅니다")
            if args.border_erode:
                size = 2 * args.border_erode + 1
                valid = cv2.erode(valid, np.ones((size, size), np.uint8))

            diff, mask = make_mask(template, image, valid, args.diff_threshold, args.open)
            band = None
            if args.edge_ignore:
                mask, band = ignore_edges(mask, template, args.edge_ignore, args.open)
            candidates = extract_boxes(mask, template, image, diff, args.min_area, args.box_pad)
            gt_out, counts = match(candidates, gt, args.iou)
            record.update(status="ok", candidate_count=len(candidates), **counts, **scores(**counts),
                          candidates=candidates, gt=gt_out)

            sample = args.out / pid
            sample.mkdir(exist_ok=True)
            imwrite(sample / "diff.png", diff)
            imwrite(sample / "mask.png", mask)
            imwrite(sample / "overlay.png", draw_overlay(image, candidates, gt_out))
            if band is not None:
                # 무시한 경계 영역 (흰색). 정합 복사본 폴더에도 함께 둔다.
                imwrite(sample / "edge_mask.png", band)
                if args.source == "aligned":
                    imwrite(args.aligned / pid / "edge_mask.png", band)
            (sample / "candidates.json").write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
        except (ValueError, OSError, cv2.error) as exc:
            # 처리하지 못한 쌍은 후보 0개: 정답은 모두 놓친 것으로 센다.
            record.update(status="skipped", error=str(exc), candidate_count=0, tp=0, fp=0, fn=len(gt))
        records.append(record)
        print(f"[{index + 1}/{len(pairs)}] {pid}: {record['status']} "
              f"TP {record['tp']} FP {record['fp']} FN {record['fn']}")

    tp, fp, fn = (sum(r[key] for r in records) for key in ("tp", "fp", "fn"))
    summary = {
        "split": args.split,
        "source": args.source,
        "pairs": len(records),
        "processed": sum(r["status"] == "ok" for r in records),
        "skipped": sum(r["status"] != "ok" for r in records),
        "skipped_ids": [r["id"] for r in records if r["status"] != "ok"],
        "gt_total": tp + fn,
        "candidate_total": tp + fp,
        "tp": tp, "fp": fp, "fn": fn,
        **scores(tp, fp, fn),
        "candidates_per_image": round((tp + fp) / len(records), 2),
        "evaluation_note": (f"후보와 정답을 IoU >= {args.iou}로 1:1 짝짓기. 결함 종류는 비교하지 않음. "
                            "처리하지 못한 쌍(정합 실패)의 정답은 FN에 포함."),
        "options": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("skipped_ids", "options")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
