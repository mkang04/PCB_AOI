"""AKAZE 정합 결과에서 차영상 기반 결함 후보와 BBox를 추출한다.

실행: python tools/akaze_defect_candidates.py
검증: python tools/akaze_defect_candidates.py --self-check
입력: outputs/misaligned_registration_results/<status>/<ID>/diagnosis.json
출력: outputs/akaze_defect_candidates/<ID>/{diff,mask,overlay}.png, candidates.json
전체 목록: candidates.csv, summary.json (보류 ID와 이유 포함).
별도 평가: evaluation.csv (이미지별), evaluation.json (전체 micro 지표·매칭·제외 목록).
결함 종류를 무시하고 IoU 내림차순으로 1:1 매칭한다. 보류 영상은 평가에서 제외한다.
BBox는 템플릿 좌표 [x1,y1,x2,y2], 오른쪽·아래 경계는 포함하지 않는다.
--merge-gap (기본 4px) 이내 조각 병합 → --box-pad (기본 8px) 여백 → NMS 중복 제거.
병합은 연결된 조각 전체에 적용된다. 실제 검출 픽셀·윤곽선과 bbox_tight는 보존한다.
--alignment-tolerance (기본 1px) 주변에 대응 밝기가 있는 경계 차이는 제외한다.
팀원 스크립트를 import하지 않으며 OpenCV와 NumPy만 사용한다.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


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
    return record["status"] == "ok" and record.get("alignment_status", "ok") == "ok"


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


def extract(template, aligned, valid, threshold, kernel_size, min_area,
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
    template = np.full((40, 40), 255, np.uint8)
    image = template.copy()
    image[10:16, 12:20] = 0
    image[:4, :4] = 0
    valid = np.full_like(image, 255)
    valid[:5] = 0
    _, mask, _, candidates = extract(template, image, valid, 127, 3, 20, box_pad=0, alignment_tolerance=0)
    assert len(candidates) == 1
    assert candidates[0]["bbox"] == [12, 10, 20, 16]
    assert candidates[0]["area_pixels"] == 48 and candidates[0]["contours"]
    padded = extract(template, image, valid, 127, 3, 20, box_pad=4, alignment_tolerance=0)[3][0]
    assert padded["bbox"] == [8, 6, 24, 20]
    assert padded["bbox_tight"] == candidates[0]["bbox"]
    assert padded["area_pixels"] == candidates[0]["area_pixels"]
    assert extract(template, image, valid, 127, 3, 20, box_pad=100, alignment_tolerance=0)[3][0]["bbox"] == [0, 0, 40, 40]
    fragments = template.copy()
    fragments[10:13, 10:13] = 0
    fragments[10:13, 15:18] = 0
    fragments[25:28, 25:28] = 0
    full_valid = np.full_like(template, 255)
    separate = extract(template, fragments, full_valid, 127, 1, 1, 0, 0, 1, alignment_tolerance=0)[3]
    merged = extract(template, fragments, full_valid, 127, 1, 1, 0, 2, 1, alignment_tolerance=0)[3]
    assert len(separate) == 3 and len(merged) == 2
    assert merged[0]["bbox_tight"] == [10, 10, 18, 13]
    assert merged[0]["area_pixels"] == 18
    assert merged[0]["centroid"] == [13.5, 11.0]
    assert len(merged[0]["contours"]) == 2
    assert np.array_equal(extract(template, fragments, full_valid, 127, 1, 1, 0, 2, 1, alignment_tolerance=0)[1],
                          extract(template, fragments, full_valid, 127, 1, 1, 0, 0, 1, alignment_tolerance=0)[1])
    overlapping = [dict(index=0, bbox=[0, 0, 10, 10], area_pixels=10),
                   dict(index=1, bbox=[1, 1, 11, 11], area_pixels=20),
                   dict(index=2, bbox=[20, 20, 30, 30], area_pixels=5)]
    reduced = suppress_overlaps(overlapping, .5)
    assert [c["area_pixels"] for c in reduced] == [20, 5]
    assert [c["index"] for c in reduced] == [0, 1]
    assert len(suppress_overlaps(overlapping, 1)) == 3
    assert suppress_overlaps([], .5) == []
    assert not mask[:5].any()
    assert not extract(template, image, valid, 127, 3, 49, alignment_tolerance=0)[3]
    assert approved(dict(status="review"), "정합 양호")
    assert not approved(dict(status="review"), None)
    assert not approved(dict(status="ok", alignment_status="failed"), None)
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
    raw = extract(reference, shifted, valid, 127, 1, 1, alignment_tolerance=0)[1]
    tolerant = extract(reference, shifted, valid, 127, 1, 1, alignment_tolerance=1)[1]
    assert raw.any() and not tolerant.any()
    shifted[25:32, 25:32] = 255
    remaining = extract(reference, shifted, valid, 127, 1, 1, alignment_tolerance=1)[1]
    assert remaining[28, 28] == 255 and not remaining[:, 50].any()
    assert not extract(reference, reference, valid, 127, 1, 1)[1].any()
    print("결함 후보·BBox·Contour·영역 제외·정합 승인 검증 통과 (파일 저장 없음)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, default=ROOT / "outputs/misaligned_registration_results")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/akaze_defect_candidates")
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
    parser.add_argument("--limit", type=int, default=0, help="0이면 전체")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if (not 0 <= args.diff_threshold < 255 or args.open_size < 1 or args.open_size % 2 == 0
            or args.min_area < 1 or args.box_pad < 0 or args.merge_gap < 0
            or not 0 < args.nms_iou <= 1 or args.alignment_tolerance < 0 or args.border_erode < 0
            or args.limit < 0 or not 0 < args.iou <= 1):
        parser.error("임계값 0~254, 홀수 커널 1 이상, 면적 1 이상, 경계·limit 0 이상이 필요합니다")
    paths = sorted(args.aligned.glob("*/*/diagnosis.json"))
    ids = [path.parent.name for path in paths]
    if len(ids) != len(set(ids)):
        parser.error("동일 ID가 여러 상태 폴더에 있습니다")
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error("정합 진단 JSON이 없습니다")
    if args.out.exists():
        parser.error("결과 폴더가 이미 있습니다. --out으로 새 폴더를 지정하세요")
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
                matrix = np.asarray(record["H"], dtype=float)
                if (record.get("H_direction") != "warped_to_reference" or matrix.shape != (3, 3)
                        or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12):
                    raise ValueError("유효한 정합 변환이 없습니다")
                template = read_gray(Path(record["reference_path"]))
                moving = read_gray(Path(record["moving_path"]))
                aligned = read_gray(path.parent / "aligned.png")
                valid = cv2.warpPerspective(np.full_like(moving, 255), matrix,
                                           (template.shape[1], template.shape[0]),
                                           flags=cv2.INTER_NEAREST, borderValue=0)
                if args.border_erode:
                    size = 2 * args.border_erode + 1
                    valid = cv2.erode(valid, np.ones((size, size), np.uint8),
                                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
                if not valid.any():
                    raise ValueError("정합 영상에 비교 가능한 영역이 없습니다")
                diff, mask, overlay, candidates = extract(template, aligned, valid,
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
