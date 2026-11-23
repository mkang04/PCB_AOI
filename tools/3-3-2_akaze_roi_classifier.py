"""후보 BBox의 템플릿·검사 ROI 쌍으로 학습하는 OpenCV Random Forest 분류기.

학습: python tools/3-3-2_akaze_roi_classifier.py --candidates outputs/akaze_inspection/defects
trainval.txt에 포함된 영상만 학습한다. 학습·추출은 사용자가 실행한다.
정답과 IoU 0.3 이상인 후보는 해당 종류, 겹침이 없는 후보는 background로 학습한다.
여러 종류가 IoU 기준을 동시에 통과하거나 겹침이 애매한 후보는 학습에서 제외한다.
"""

import argparse
import importlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = {0: "background", 1: "open", 2: "short", 3: "mousebite",
               4: "spur", 5: "copper", 6: "pin-hole"}
FEATURE_VERSION = "paired_gray_signed_32_v1"
FEATURE_COUNT = 32 * 32 * 3 + 4


def read_labels(path):
    labels = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        values = list(map(int, line.split()))
        if (len(values) != 5 or values[2] <= values[0] or values[3] <= values[1]
                or values[4] not in range(1, 7)):
            raise ValueError(f"잘못된 정답 라벨: {path}: {line}")
        labels.append(values)
    return labels


def roi_features(template, image, bbox):
    if template.shape != image.shape or template.ndim != 2:
        raise ValueError("분류 입력 영상의 크기가 다르거나 회색조 영상이 아닙니다")
    x1, y1, x2, y2 = bbox
    height, width = template.shape
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"유효하지 않은 후보 BBox: {bbox}")
    reference = template[y1:y2, x1:x2].astype(np.float32) / 255
    inspected = image[y1:y2, x1:x2].astype(np.float32) / 255
    difference = inspected - reference
    pixels = [cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA).ravel()
              for crop in (reference, inspected, difference)]
    geometry = np.float32([(x2-x1)/width, (y2-y1)/height,
                           np.mean(difference < -.5), np.mean(difference > .5)])
    return np.concatenate([*pixels, geometry]).astype(np.float32)


def load_classifier(path):
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    if metadata.get("feature_version") != FEATURE_VERSION or metadata.get("classes") != {str(k): v for k, v in CLASS_NAMES.items()}:
        raise ValueError("분류 모델의 특징 또는 클래스 정보가 현재 코드와 다릅니다")
    if metadata.get("training_split") not in ("train", "trainval"):
        raise ValueError("train 또는 trainval에서 학습한 분류 모델이 필요합니다")
    model = cv2.ml.RTrees_load(str(path))
    if not model.isTrained() or model.getVarCount() != FEATURE_COUNT:
        raise ValueError("학습되지 않았거나 입력 특징 크기가 다른 분류 모델입니다")
    return model


def classify_candidates(model, template, image, candidates):
    if not candidates:
        return
    features = np.stack([roi_features(template, image, c["bbox"]) for c in candidates])
    _, predictions = model.predict(features)
    for candidate, prediction in zip(candidates, predictions.ravel()):
        class_id = int(prediction)
        if class_id not in CLASS_NAMES:
            raise ValueError(f"모델이 알 수 없는 종류를 반환했습니다: {class_id}")
        candidate.update(class_id=class_id, class_name=CLASS_NAMES[class_id])


def overlap(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def training_class(bbox, labels, threshold):
    overlaps = [(overlap(bbox, label[:4]), label[4]) for label in labels]
    classes = {cls for value, cls in overlaps if value >= threshold}
    if len(classes) == 1:
        return classes.pop()
    if not any(value > 0 for value, _ in overlaps):
        return 0
    return None


def self_check():
    template = np.full((64, 64), 255, np.uint8)
    image = template.copy()
    image[20:30, 20:30] = 0
    feature = roi_features(template, image, [16, 16, 34, 34])
    assert feature.shape == (FEATURE_COUNT,) and np.isfinite(feature).all()
    assert feature[-2] > 0 and feature[-1] == 0
    labels = [[20, 20, 30, 30, 1]]
    assert training_class([20, 20, 30, 30], labels, .3) == 1
    assert training_class([0, 0, 10, 10], labels, .3) == 0
    assert training_class([29, 29, 35, 35], labels, .3) is None
    assert training_class([20, 20, 30, 30], labels + [[20, 20, 30, 30, 2]], .3) is None
    print("ROI 특징과 학습 라벨 할당 검증 통과")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, help="저장된 후보 결과 폴더")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/akaze_inspection/classifier/model.yml")
    parser.add_argument("--iou", type=float, default=.3)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--train-list", type=Path, help="공통 데이터셋의 train_ids.txt. 지정된 ID만 학습")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if args.candidates is None or not 0 < args.iou <= 1:
        parser.error("--candidates와 0 초과 1 이하의 --iou가 필요합니다")
    if args.out.suffix.lower() not in (".yml", ".yaml", ".xml"):
        parser.error("모델 확장자는 .yml, .yaml 또는 .xml이어야 합니다")
    if args.out.exists() or args.out.with_suffix(".json").exists():
        parser.error("모델 파일이 이미 있습니다. --out으로 새 경로를 지정하세요")
    extraction = importlib.import_module("3-3_akaze_defect_candidates")
    requested = None
    manifest = None
    if args.train_list:
        from detection_experiment import load_manifest, rf_registration, transform_box, validate_rf_input
        manifest = load_manifest(args.train_list.parent)
        if manifest["coordinate_space"] != "warped_xyxy":
            parser.error("--train-list는 warped 좌표의 공통 데이터셋을 사용하세요")
        requested_ids = args.train_list.read_text(encoding="utf-8-sig").split()
        requested = set(requested_ids)
        if not requested or len(requested_ids) != len(requested):
            parser.error("--train-list에는 중복 없는 train ID가 1개 이상 필요합니다")
        common_train = {r["id"]: r for r in manifest["records"] if r["split"] == "train"}
        if requested != set(common_train):
            parser.error("--train-list와 manifest의 train ID가 다릅니다")
    features, targets, image_ids, ignored = [], [], [], 0
    sample_counts = {}
    for path in sorted(args.candidates.glob("*/candidates.json")):
        result = json.loads(path.read_text(encoding="utf-8-sig"))
        if requested is not None and result["id"] not in requested:
            continue
        diagnosis_path = Path(result["diagnosis_path"])
        record = json.loads(diagnosis_path.read_text(encoding="utf-8-sig"))
        if requested is not None:
            record = rf_registration(record, result)
        if requested is None and not extraction.select_split([diagnosis_path], "trainval"):
            continue
        if requested is not None:
            expected = common_train[result["id"]]
            if result.get("inspection_source") != "aligned":
                parser.error(f"공통 RF 학습에는 정합 영상이 필요합니다 {result['id']}")
            try:
                matrix = validate_rf_input(record, expected)
            except ValueError as exc:
                parser.error(str(exc))
            labels = []
            for truth in expected["truth"]:
                bbox = transform_box(truth["bbox"], matrix, expected["width"], expected["height"])
                if bbox is not None:
                    labels.append([*bbox, truth["class_id"] + 1])
        else:
            label = json.loads(Path(record["label_path"]).read_text(encoding="utf-8-sig"))
            labels = read_labels(Path(record["config"]["data"]) / label["src_label"])
        template = extraction.read_gray(Path(record["reference_path"]))
        image_path = result.get("inspection_image_path", str(diagnosis_path.parent / "aligned.png"))
        image = extraction.read_gray(Path(image_path))
        before = len(targets)
        for candidate in result["candidates"]:
            target = training_class(candidate["bbox"], labels, args.iou)
            if target is None:
                ignored += 1
                continue
            features.append(roi_features(template, image, candidate["bbox"]))
            targets.append(target)
        if len(targets) > before:
            if result["id"] in sample_counts:
                parser.error(f"학습 결과 ID 중복 {result['id']}")
            image_ids.append(result["id"])
            sample_counts[result["id"]] = len(targets) - before
    counts = Counter(targets)
    missing = [CLASS_NAMES[cls] for cls in range(1, 7) if not counts[cls]]
    if missing:
        parser.error(f"학습 후보에 없는 종류가 있습니다: {', '.join(missing)}")
    model = cv2.ml.RTrees_create()
    model.setMaxDepth(16)
    model.setMinSampleCount(2)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 200, 0))
    cv2.setRNGSeed(0)
    samples = np.stack(features).astype(np.float32)
    responses = np.asarray(targets, dtype=np.int32)
    if not model.train(samples, cv2.ml.ROW_SAMPLE, responses):
        raise RuntimeError("ROI 분류 모델 학습에 실패했습니다")
    metadata = dict(feature_version=FEATURE_VERSION, classes=CLASS_NAMES,
                    training_split="train" if requested is not None else "trainval",
                    truth_source="manifest warped boxes -> actual RF registration H" if requested is not None else "original temp labels",
                    requested_training_ids=sorted(requested) if requested is not None else None,
                    training_ids=image_ids, sample_count=len(targets),
                    per_image_sample_counts=sample_counts,
                    dataset_hash=manifest["dataset_hash"] if manifest else None,
                    split_hash=manifest["split_hash"] if manifest else None,
                    class_counts={CLASS_NAMES[cls]: counts[cls] for cls in CLASS_NAMES},
                    ambiguous_ignored=ignored, iou_threshold=args.iou,
                    candidates_root=str(args.candidates.resolve()),
                    extraction_options=json.loads((args.candidates / "summary.json").read_text(encoding="utf-8-sig")).get("options", {}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out))
    args.out.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"학습 완료: {args.out}, 후보 {len(targets)}개, 종류별 {metadata['class_counts']}")


if __name__ == "__main__":
    main()
