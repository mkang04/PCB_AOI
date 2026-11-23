"""저장된 정합 결과에서 결함 후보를 추출하고 Precision·Recall·F1을 평가한다.

모든 명령어는 프로젝트 최상위 PCB_AOI 폴더의 (pcb) 환경에서 실행한다.
best.json과 기본 분류기 outputs/akaze_inspection/classifier/model.yml이 필요하다.

■ 기본 실행 (전체 이미지, 정합 결과와 분류기 모델이 준비된 경우)
python tools/3-3_akaze_defect_candidates.py

■ test 데이터만 실행하는 순서 (분류기 모델이 준비된 경우)
1. test 정합
python tools/3-2_akaze_registration.py --split test
2. 최신 test 정합 검토 후 판정을 저장하고 GUI 닫기
python tools/3-2-1_akaze_review_ui.py --split test
3. 최신 완료 test 정합에서 후보 추출·종류 예측·평가
python tools/3-3_akaze_defect_candidates.py --split test
4. 최신 완료 test 결함 결과 확인
python tools/3-3-1_akaze_defect_review_ui.py --split test

■ 분류기 모델이 없을 때 최초 학습
python tools/3-2_akaze_registration.py
python tools/3-3_akaze_defect_candidates.py --split trainval --no-classifier
추출 완료 시 출력된 defects_trainval_날짜시간 폴더를 --candidates에 지정한다.
아래 경로의 날짜·시간은 실제 저장된 값으로 바꾸어 실행한다.
python tools/3-3-2_akaze_roi_classifier.py --candidates outputs/akaze_inspection/defects_trainval_20261116_143000_123456
학습이 끝나면 위 test 실행 순서로 진행한다. 학습 데이터·추출 설정을 바꾸면 재학습한다.
기존 모델로 재학습할 때는 --out으로 새 모델 경로를 지정하고, 추출에 --classifier로 연결한다.

■ 분류 없이 test 후보 추출·위치 평가
python tools/3-3_akaze_defect_candidates.py --split test --no-classifier

■ 파일 저장 없이 코드 자체 검증
python tools/3-3_akaze_defect_candidates.py --self-check

--out을 지정하면 그 경로를 접두사로 사용해 날짜·시간을 붙인다.
--aligned 생략 시 해당 분할의 최신 완료 정합을 자동 선택한다. 특정 실행은 실제 정합 폴더를 지정한다.
흰색 강제 OK 영상도 처리한다. 원래 정합이 불량하면 원본 test와 temp를 비교한다.
마스크 처리: 3×3 열림 → 템플릿 배선 경계 1px 제거 → 3×3 열림.
최종 평가: --split test (각 정합 기록의 데이터 폴더에 있는 test.txt 기준).
후보 종류 예측: --classifier outputs/akaze_inspection/classifier/model.yml
"""

import argparse
from time import perf_counter
import csv
import hashlib
import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from run_paths import create_run_directory, latest_run

# 분류기 파일 이름 앞에 번호가 붙어 있어 파일 이름으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parent))
_classifier = importlib.import_module("3-3-2_akaze_roi_classifier")
CLASS_NAMES, classify_candidates = _classifier.CLASS_NAMES, _classifier.classify_candidates
load_classifier, read_labels = _classifier.load_classifier, _classifier.read_labels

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
    return record["status"] == "ok" and (
        record.get("white_forced_ok", False) or record.get("alignment_status", "ok") == "ok")


def load_defect_inputs(record, folder):
    template = read_gray(Path(record["reference_path"]))
    manual_path = folder / "manual_alignment.json"
    if manual_path.is_file():
        manual = json.loads(manual_path.read_text(encoding="utf-8-sig"))
        matrix = np.asarray(manual.get("H"), dtype=float)
        if (manual.get("id") != record["id"] or manual.get("method") != "manual_rigid"
                or manual.get("H_direction") != "warped_to_reference" or matrix.shape != (3, 3)
                or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12):
            raise ValueError("수동 H의 ID·방향·행렬이 유효하지 않습니다")
        moving = read_gray(Path(record["moving_path"]))
        size = (template.shape[1], template.shape[0])
        aligned = cv2.warpPerspective(moving, matrix, size, borderValue=255)
        valid = cv2.warpPerspective(np.full_like(moving, 255), matrix, size,
                                    flags=cv2.INTER_NEAREST, borderValue=0)
        record.update(H=matrix.tolist(), H_direction="warped_to_reference", registration_method="manual")
        image_path = folder / "aligned.png"  # 실제 수동 입력은 추출 실행 폴더에 별도 저장한다.
        source = "aligned"
    elif record.get("white_forced_ok") and record.get("alignment_status") != "ok":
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
            box_pad=8, merge_gap=4, nms_iou=.5, edge_ignore=1):
    if template.shape != aligned.shape or valid.shape != template.shape:
        raise ValueError("템플릿·정합 영상·유효 마스크의 크기가 다릅니다")
    diff = cv2.absdiff(template, aligned)
    diff[valid == 0] = 0
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if edge_ignore:
        copper = (template < 128).astype(np.uint8)
        edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                               (2*edge_ignore+1, 2*edge_ignore+1))
        edge_band = cv2.morphologyEx(copper, cv2.MORPH_GRADIENT, edge_kernel)
        mask[edge_band > 0] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask[valid == 0] = 0
    # 팽창은 조각을 묶는 데만 사용하고 검출 면적·윤곽선은 원래 픽셀로 계산한다.
    grouped = cv2.dilate(mask, np.ones((merge_gap+1, merge_gap+1), np.uint8)) if merge_gap else mask
    grouped[valid == 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    candidates = []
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
    return diff, mask, draw_candidates(aligned, candidates), candidates


def draw_candidates(aligned, candidates):
    overlay = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
    for candidate in candidates:
        contours = [np.asarray(c, dtype=np.int32).reshape(-1, 1, 2) for c in candidate["contours"]]
        bbox = candidate["bbox"]
        cv2.drawContours(overlay, contours, -1, (0, 200, 255), 1)
        cv2.rectangle(overlay, (bbox[0], bbox[1]), (bbox[2]-1, bbox[3]-1), (0, 0, 255), 1)
        if "class_name" in candidate:
            cv2.putText(overlay, candidate["class_name"], (bbox[0], max(14, bbox[1]-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 220), 1, cv2.LINE_AA)
    return overlay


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


def evaluate_types(candidates, labels, iou_threshold):
    per_class = []
    for class_id in range(1, 7):
        predicted = [c["bbox"] for c in candidates if c["class_id"] == class_id]
        truth = [label[:4] for label in labels if label[4] == class_id]
        counts = evaluate_boxes(predicted, truth, iou_threshold)
        per_class.append(dict(class_id=class_id, class_name=CLASS_NAMES[class_id],
                              **{key: counts[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1")}))
    overall = metrics(*(sum(row[key] for row in per_class) for key in ("tp", "fp", "fn")))
    # 위치 매칭된 정답의 실제 종류(행)와 예측 종류(열 0~6)를 집계한다.
    confusion = np.zeros((6, 7), np.int64)
    spatial = evaluate_boxes([c["bbox"] for c in candidates], [label[:4] for label in labels], iou_threshold)
    for match in spatial["matches"]:
        actual = labels[match["gt_index"]][4]
        predicted = candidates[match["candidate_index"]]["class_id"]
        confusion[actual-1, predicted] += 1
    return dict(**overall, per_class=per_class, confusion_matrix=confusion.tolist())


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
            labels = read_labels(gt_path)
            truth = [label[:4] for label in labels]
            evaluation = evaluate_boxes([c["bbox"] for c in result["candidates"]], truth, iou_threshold)
            row = dict(id=result["id"], gt_path=str(gt_path), gt_count=len(truth),
                       candidate_count=len(result["candidates"]), **evaluation)
            if result.get("classification_model"):
                row["classification"] = evaluate_types(result["candidates"], labels, iou_threshold)
                row.update({f"class_{key}": row["classification"][key]
                            for key in ("tp", "fp", "fn", "precision", "recall", "f1")})
            rows.append(row)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            excluded.append(dict(id=result["id"], reason=f"evaluation_error: {exc}"))
    totals = metrics(*(sum(row[key] for row in rows) for key in ("tp", "fp", "fn")))
    report = dict(**totals, evaluated_images=len(rows), excluded_images=len(excluded),
                  iou_threshold=iou_threshold, matching="greedy IoU descending, one-to-one, class-agnostic",
                  aggregation="micro; skipped and invalid GT excluded; undefined metrics are null",
                  images=rows, excluded=excluded)
    classified = [row["classification"] for row in rows if "classification" in row]
    if classified:
        typed_totals = metrics(*(sum(row[key] for row in classified) for key in ("tp", "fp", "fn")))
        per_class = []
        for index, class_id in enumerate(range(1, 7)):
            counts = metrics(*(sum(row["per_class"][index][key] for row in classified) for key in ("tp", "fp", "fn")))
            per_class.append(dict(class_id=class_id, class_name=CLASS_NAMES[class_id], **counts))
        confusion = np.sum([row["confusion_matrix"] for row in classified], axis=0)
        report["classification"] = dict(**typed_totals, evaluated_images=len(classified), per_class=per_class,
            matching="IoU threshold and same predicted class; background predictions excluded",
            confusion_rows=[CLASS_NAMES[cls] for cls in range(1, 7)],
            confusion_columns=[CLASS_NAMES[cls] for cls in range(7)],
            confusion_note="Location-matched pairs only; misses and unmatched predictions appear in TP/FP/FN",
            confusion_matrix=confusion.tolist())
    with (output / "evaluation.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["id", "gt_count", "candidate_count", "tp", "fp", "fn", "precision", "recall", "f1",
                  "class_tp", "class_fp", "class_fn", "class_precision", "class_recall", "class_f1"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"평가 {len(rows)}장, 제외 {len(excluded)}장: {totals}")
    return report


def select_split(paths, split):
    if split == "all":
        return paths
    selected = []
    split_ids = {}
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        split_path = Path(record["config"]["data"]) / f"{split}.txt"
        if split_path not in split_ids:
            split_ids[split_path] = {Path(line.split()[0]).stem
                                    for line in split_path.read_text(encoding="utf-8-sig").splitlines()
                                    if line.strip()}
        if path.parent.name in split_ids[split_path]:
            selected.append(path)
    return selected


def self_check():
    typed = evaluate_types([dict(bbox=[0, 0, 10, 10], class_id=1)], [[0, 0, 10, 10, 1]], .3)
    assert typed["tp"] == 1 and typed["fp"] == 0 and typed["fn"] == 0
    wrong = evaluate_types([dict(bbox=[0, 0, 10, 10], class_id=2)], [[0, 0, 10, 10, 1]], .3)
    assert wrong["tp"] == 0 and wrong["fp"] == 1 and wrong["fn"] == 1
    assert wrong["confusion_matrix"][0][2] == 1
    background = evaluate_types([dict(bbox=[0, 0, 10, 10], class_id=0)], [[0, 0, 10, 10, 1]], .3)
    assert background["fp"] == 0 and background["fn"] == 1
    from unittest.mock import patch
    sample_paths = [Path("ok/train/diagnosis.json"), Path("ok/test/diagnosis.json")]
    def split_fixture(path, **kwargs):
        if path.name == "diagnosis.json":
            return json.dumps({"config": {"data": "data"}})
        return "group/test.jpg group/test.txt\n"
    with patch.object(Path, "read_text", split_fixture):
        assert select_split(sample_paths, "test") == sample_paths[1:]
        assert select_split(sample_paths, "all") == sample_paths
    template = np.full((40, 40), 255, np.uint8)
    image = template.copy()
    assert np.array_equal(draw_candidates(image, []), cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    image[10:16, 12:20] = 0
    image[:4, :4] = 0
    valid = np.full_like(image, 255)
    valid[:5] = 0
    _, mask, _, candidates = extract_candidates(template, image, valid, 127, 3, 20, box_pad=0, edge_ignore=0)
    assert len(candidates) == 1
    assert candidates[0]["bbox"] == [12, 10, 20, 16]
    assert candidates[0]["area_pixels"] == 48 and candidates[0]["contours"]
    padded = extract_candidates(template, image, valid, 127, 3, 20, box_pad=4, edge_ignore=0)[3][0]
    assert padded["bbox"] == [8, 6, 24, 20]
    assert padded["bbox_tight"] == candidates[0]["bbox"]
    assert padded["area_pixels"] == candidates[0]["area_pixels"]
    assert extract_candidates(template, image, valid, 127, 3, 20, box_pad=100, edge_ignore=0)[3][0]["bbox"] == [0, 0, 40, 40]
    fragments = template.copy()
    fragments[10:13, 10:13] = 0
    fragments[10:13, 15:18] = 0
    fragments[25:28, 25:28] = 0
    full_valid = np.full_like(template, 255)
    separate = extract_candidates(template, fragments, full_valid, 127, 1, 1, 0, 0, 1, edge_ignore=0)[3]
    merged = extract_candidates(template, fragments, full_valid, 127, 1, 1, 0, 2, 1, edge_ignore=0)[3]
    assert len(separate) == 3 and len(merged) == 2
    assert merged[0]["bbox_tight"] == [10, 10, 18, 13]
    assert merged[0]["area_pixels"] == 18
    assert merged[0]["centroid"] == [13.5, 11.0]
    assert len(merged[0]["contours"]) == 2
    assert np.array_equal(extract_candidates(template, fragments, full_valid, 127, 1, 1, 0, 2, 1, edge_ignore=0)[1],
                          extract_candidates(template, fragments, full_valid, 127, 1, 1, 0, 0, 1, edge_ignore=0)[1])
    overlapping = [dict(index=0, bbox=[0, 0, 10, 10], area_pixels=10),
                   dict(index=1, bbox=[1, 1, 11, 11], area_pixels=20),
                   dict(index=2, bbox=[20, 20, 30, 30], area_pixels=5)]
    reduced = suppress_overlaps(overlapping, .5)
    assert [c["area_pixels"] for c in reduced] == [20, 5]
    assert [c["index"] for c in reduced] == [0, 1]
    assert len(suppress_overlaps(overlapping, 1)) == 3
    assert suppress_overlaps([], .5) == []
    assert not mask[:5].any()
    assert not extract_candidates(template, image, valid, 127, 3, 49, edge_ignore=0)[3]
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
    raw = extract_candidates(reference, shifted, valid, 127, 1, 1, edge_ignore=0)[1]
    tolerant = extract_candidates(reference, shifted, valid, 127, 1, 1, edge_ignore=1)[1]
    assert raw.any() and not tolerant.any()
    shifted[25:32, 25:32] = 255
    remaining = extract_candidates(reference, shifted, valid, 127, 1, 1, edge_ignore=1)[1]
    assert remaining[28, 28] == 255 and not remaining[:, 50].any()
    assert not extract_candidates(reference, reference, valid, 127, 1, 1)[1].any()
    white_template = np.full((40, 40), 255, np.uint8)
    small_defect = white_template.copy()
    small_defect[15:18, 15:18] = 0
    full_valid = np.full_like(white_template, 255)
    small_mask = extract_candidates(white_template, small_defect, full_valid,
                                    127, 3, 1, merge_gap=0, edge_ignore=1)[1]
    assert np.count_nonzero(small_mask) == 9
    assert small_mask[15:18, 15:18].all()
    print("결함 후보·BBox·Contour·영역 제외·정합 승인 검증 통과 (파일 저장 없음)")


def detect_defects(template, aligned, valid, args, classifier=None):
    # 영상 한 장의 결함 후보 추출·종류 예측 (일괄 처리와 GUI가 함께 사용)
    if args.border_erode:
        size = 2 * args.border_erode + 1
        valid = cv2.erode(valid, np.ones((size, size), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if not valid.any():
        raise ValueError("정합 영상에 비교 가능한 영역이 없습니다")
    diff, mask, overlay, candidates = extract_candidates(template, aligned, valid,
        args.diff_threshold, args.open_size, args.min_area,
        args.box_pad, args.merge_gap, args.nms_iou, args.edge_ignore)
    if classifier is not None:
        classify_candidates(classifier, template, aligned, candidates)
        candidates = [c for c in candidates if c["class_id"] != 0]
        for candidate_index, candidate in enumerate(candidates):
            candidate["index"] = candidate_index
        overlay = draw_candidates(aligned, candidates)
    return diff, mask, overlay, candidates


def extract_dataset(args):
    paths = sorted(args.aligned.glob("*/*/diagnosis.json"))
    paths = select_split(paths, args.split)
    ids = [path.parent.name for path in paths]
    if len(ids) != len(set(ids)):
        raise ValueError("동일 ID가 여러 상태 폴더에 있습니다")
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError("정합 진단 JSON이 없습니다")
    classifier = load_classifier(args.classifier) if args.classifier else None
    classifier_hash = hashlib.sha256(args.classifier.read_bytes()).hexdigest() if args.classifier else None
    reviews = {}
    review_path = args.aligned / "manual_reviews.csv"
    if review_path.exists():
        with review_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                reviews[(row["status"], row["id"])] = row["judgment"]
    args.out, args.run_started_at = create_run_directory(args.out)
    args.run_id = args.out.name
    print(f"정합 입력 경로: {args.aligned}\n이번 결함 추출 저장 경로: {args.out}", flush=True)
    records = []
    with (args.out / "candidates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "index", "x1", "y1", "x2", "y2", "area_pixels",
                                                    "class_id", "class_name"])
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
                if record.get("registration_method") == "manual":
                    sample = args.out / result["id"]
                    sample.mkdir(exist_ok=True)
                    manual_image = sample / "inspection.png"
                    write_png(manual_image, aligned)
                    image_path = str(manual_image.resolve())
                result.update(inspection_image_path=image_path, inspection_source=source,
                              registration_H=record.get("H"), registration_H_direction=record.get("H_direction"),
                              registration_method=record.get("registration_method", "automatic"))
                started = perf_counter()
                diff, mask, overlay, candidates = detect_defects(template, aligned, valid, args, classifier)
                result["processing_ms"] = (perf_counter() - started) * 1000
                sample = args.out / result["id"]
                sample.mkdir(exist_ok=True)
                for name, image in [("diff", diff), ("mask", mask), ("overlay", overlay)]:
                    write_png(sample / f"{name}.png", image)
                result.update(status="processed", candidate_count=len(candidates), candidates=candidates,
                              classification_model_sha256=classifier_hash,
                              classification_model=str(args.classifier.resolve()) if args.classifier else None)
                (sample / "candidates.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                for candidate in candidates:
                    x1, y1, x2, y2 = candidate["bbox"]
                    writer.writerow(dict(id=result["id"], index=candidate["index"],
                                         x1=x1, y1=y1, x2=x2, y2=y2, area_pixels=candidate["area_pixels"],
                                         class_id=candidate.get("class_id"), class_name=candidate.get("class_name")))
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
    save_evaluation(records, args.out, args.iou)
    summary_path = args.out / "summary.json.tmp"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.replace(args.out / "summary.json")
    print(f"저장 완료: {args.out}")


def build_parser():
    # GUI도 같은 기본값을 쓰도록 parser 생성을 분리한다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, help="정합 실행 폴더. 생략하면 해당 split의 최신 완료 결과")
    parser.add_argument("--out", type=Path, help="저장 경로 접두사. 실행 날짜·시간을 붙여 새 폴더 생성")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--split", choices=["all", "trainval", "test"], default="all",
                        help="test는 test.txt에 포함된 최종 평가 대상만 처리")
    parser.add_argument("--diff-threshold", type=int, default=127)
    parser.add_argument("--open-size", type=int, default=3)
    parser.add_argument("--min-area", type=int, default=20)
    parser.add_argument("--box-pad", type=int, default=8, help="후보 BBox 사방의 여백(px), 0이면 원래 크기")
    parser.add_argument("--merge-gap", type=int, default=4, help="조각 사이 병합 간격(px), 0이면 병합 안 함")
    parser.add_argument("--edge-ignore", "--alignment-tolerance", dest="edge_ignore", type=int, default=1,
                        help="템플릿 배선 경계 제외 폭(px), 제거 후 열림 추가. 0이면 경계 제거 생략")
    parser.add_argument("--nms-iou", type=float, default=.5, help="이 IoU를 초과하는 중복 후보 제거, 1이면 제거 안 함")
    parser.add_argument("--iou", type=float, default=.3, help="평가 BBox 매칭의 최소 IoU (기본 0.3)")
    parser.add_argument("--border-erode", type=int, default=3)
    parser.add_argument("--self-check", action="store_true")
    classification = parser.add_mutually_exclusive_group()
    classification.add_argument("--classifier", type=Path,
                                default=ROOT / "outputs/akaze_inspection/classifier/model.yml",
                                help="분류 모델 경로 (기본: outputs/akaze_inspection/classifier/model.yml)")
    classification.add_argument("--no-classifier", dest="classifier", action="store_const", const=None,
                                help="분류 없이 후보 추출 (최초 학습 데이터 생성용)")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if args.out is None:
        suffix = "" if args.split == "all" else f"_{args.split}"
        args.out = ROOT / f"outputs/akaze_inspection/defects{suffix}"
    if (not 0 <= args.diff_threshold < 255 or args.open_size < 1 or args.open_size % 2 == 0
            or args.min_area < 1 or args.box_pad < 0 or args.merge_gap < 0
            or not 0 < args.nms_iou <= 1 or args.edge_ignore < 0 or args.border_erode < 0
            or args.limit < 0 or not 0 < args.iou <= 1):
        parser.error("Invalid defect extraction options")
    try:
        if args.aligned is None:
            suffix = "_test" if args.split == "test" else ""
            args.aligned = latest_run(ROOT / f"outputs/akaze_inspection/registration{suffix}")
        extract_dataset(args)
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
