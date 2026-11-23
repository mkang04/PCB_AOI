"""DeepPCB 공통 좌표, 데이터 무결성 및 검출 결과 형식."""

import csv
import hashlib
import importlib
import json
import math
import platform
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = importlib.import_module("4-0_deeppcb_to_yolo").CLASS_NAMES
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset/DeepPCB-warped-detection"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transform_box(box, matrix, width, height):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("유효하지 않은 H 행렬")
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]]) @ matrix.T
    denominators = corners[:, 2]
    if np.any(abs(denominators) < 1e-10) or denominators.min() * denominators.max() <= 0:
        raise ValueError("박스 내부에서 원근 좌표가 무한대가 됩니다")
    points = corners[:, :2] / denominators[:, None]
    low, high = points.min(axis=0), points.max(axis=0)
    result = np.clip([*low, *high], [0, 0, 0, 0], [width, height, width, height]).tolist()
    return result if result[2] > result[0] and result[3] > result[1] else None


def rf_registration(diagnosis, detail):
    """후보 생성 당시 실제 사용한 H를 우선해 이후 수동 편집과 분리한다."""
    if "registration_H" not in detail:
        return diagnosis
    result = dict(diagnosis, H=detail["registration_H"], H_direction=detail["registration_H_direction"])
    if detail.get("registration_method") == "manual":
        result["config"] = dict(diagnosis.get("config", {}), local_grid=0)
    return result


def validate_rf_input(diagnosis, record, require_alignment=True):
    """생성 H 대신 실제 입력 이미지와 RF가 사용한 전역 정합 좌표를 검증한다."""
    if diagnosis.get("id") != record["id"] or file_hash(Path(diagnosis["moving_path"])) != record["image_sha256"]:
        raise ValueError(f"RF 입력 이미지가 공통 데이터와 다릅니다 {record['id']}")
    if not require_alignment:
        return None
    matrix = np.asarray(diagnosis.get("H"), dtype=float)
    config = diagnosis.get("config", {})
    if (diagnosis.get("H_direction") != "warped_to_reference" or config.get("reference", "temp") != "temp"
            or config.get("local_grid", 0) != 0 or matrix.shape != (3, 3)
            or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12):
        raise ValueError(f"RF는 temp 기준의 유효한 전역 H와 local_grid=0이 필요합니다 {record['id']}")
    return matrix


def read_yolo(path, width, height):
    boxes = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"라벨 열 개수 오류 {path}")
        cls = int(values[0])
        cx, cy, w, h = map(float, values[1:])
        bbox = [(cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height]
        validate_box(dict(class_id=cls, bbox=bbox), width, height, tolerance=.001)
        boxes.append(dict(class_id=cls, bbox=np.clip(bbox, 0, [width, height, width, height]).tolist()))
    return boxes


def validate_box(box, width, height, tolerance=0):
    cls, bbox = box["class_id"], box["bbox"]
    if type(cls) is not int or not 0 <= cls < len(CLASS_NAMES):
        raise ValueError(f"클래스는 0~5 정수여야 합니다 {cls}")
    if len(bbox) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bbox):
        raise ValueError(f"유효하지 않은 bbox {bbox}")
    x1, y1, x2, y2 = bbox
    if not (-tolerance <= x1 < x2 <= width+tolerance and -tolerance <= y1 < y2 <= height+tolerance):
        raise ValueError(f"이미지 범위 밖 bbox {bbox}")


def load_manifest(dataset, verify_files=True):
    dataset = Path(dataset)
    manifest = read_json(dataset / "manifest.json")
    records = manifest["records"]
    if manifest["class_names"] != CLASS_NAMES or manifest["coordinate_space"] not in ("warped_xyxy", "aligned_xyxy"):
        raise ValueError("데이터셋 클래스 또는 좌표계가 다릅니다")
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)) or any(r["split"] not in ("train", "val", "test") for r in records):
        raise ValueError("중복 ID 또는 split 오류")
    if digest(records) != manifest["dataset_hash"]:
        raise ValueError("데이터 manifest가 변경됐습니다")
    expected_split = digest(sorted((r["id"], r["split"]) for r in records))
    if expected_split != manifest["split_hash"]:
        raise ValueError("split 해시가 다릅니다")
    if verify_files:
        if file_hash(dataset / "data.yaml") != manifest["data_yaml_sha256"]:
            raise ValueError("data.yaml이 변경됐습니다")
        for record in records:
            for key in ("image", "label"):
                if file_hash(dataset / record[key]) != record[key + "_sha256"]:
                    raise ValueError(f"{record['id']} {key} 파일이 변경됐습니다")
            record_truth = read_yolo(dataset / record["label"], record["width"], record["height"])
            if record_truth != record["truth"]:
                raise ValueError(f"{record['id']} 라벨과 manifest가 다릅니다")
    return manifest


def verify_compatible_manifest(dataset, manifest, other):
    """라벨 줄바꿈만 다른 manifest를 로컬 실파일과 대조한다."""
    for key in ("split_hash", "coordinate_space", "class_names"):
        if other[key] != manifest[key]:
            raise ValueError(f"호환 manifest의 {key}가 다릅니다")
    if digest(other["records"]) != other["dataset_hash"]:
        raise ValueError("호환 manifest의 데이터셋 해시가 유효하지 않습니다")
    if len(other["records"]) != len(manifest["records"]):
        raise ValueError("호환 manifest의 이미지 개수가 다릅니다")
    for local, remote in zip(manifest["records"], other["records"]):
        if {k: v for k, v in local.items() if k != "label_sha256"} != {
                k: v for k, v in remote.items() if k != "label_sha256"}:
            raise ValueError(f"이미지·GT·H 또는 split이 다릅니다 {local['id']}")
        data = (Path(dataset) / local["label"]).read_bytes().replace(b"\r\n", b"\n")
        hashes = {hashlib.sha256(data).hexdigest(),
                  hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest()}
        if remote["label_sha256"] not in hashes:
            raise ValueError(f"줄바꿈 이외의 라벨 차이가 있습니다 {local['id']}")


def hardware():
    return dict(platform=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
                opencv=cv2.__version__, timing="preprocess+inference+postprocess, file I/O excluded")


def prediction_bundle(manifest, method, images, provenance):
    return dict(schema_version=1, method=method, coordinate_space=manifest["coordinate_space"], class_names=CLASS_NAMES,
                dataset_hash=manifest["dataset_hash"], split_hash=manifest["split_hash"],
                provenance=provenance, images=images)


def validate_predictions(bundle, manifest):
    if bundle["method"] not in ("rf", "rfdetr", "yolo"):
        raise ValueError("방법은 rf, rfdetr, yolo 중 하나여야 합니다")
    if bundle["method"] != "rf" and bundle["provenance"].get("minimum_score") != .05:
        raise ValueError("딥러닝 결과는 confidence 0.05부터 보존하고 minimum_score에 기록해야 합니다")
    for key in ("dataset_hash", "split_hash", "coordinate_space", "class_names"):
        if bundle[key] != manifest[key]:
            raise ValueError(f"검출 결과의 {key}가 공통 데이터셋과 다릅니다")
    records = {r["id"]: r for r in manifest["records"] if r["split"] in ("val", "test")}
    images = bundle["images"]
    if len(images) != len(records) or {r["id"] for r in images} != set(records):
        raise ValueError(f"결과에는 중복 없이 공통 데이터셋의 val·test {len(records)}장 모두가 필요합니다")
    for image in images:
        record = records[image["id"]]
        if image["split"] != record["split"] or image["status"] not in ("ok", "failed"):
            raise ValueError(f"잘못된 split 또는 처리 상태 {image['id']}")
        if image["status"] == "failed" and image["predictions"]:
            raise ValueError("실패 이미지에는 예측을 넣을 수 없습니다")
        elapsed = image.get("time_ms")
        if elapsed is not None and (not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError("처리 시간 오류")
        for box in image["predictions"]:
            validate_box(box, record["width"], record["height"])
            score = box.get("score")
            if bundle["method"] != "rf" and (not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1):
                raise ValueError("딥러닝 예측에는 0~1 confidence가 필요합니다")


def save_predictions(output, bundle, manifest):
    validate_predictions(bundle, manifest)
    write_json(output / "predictions.json", bundle)
    with (output / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["id", "split", "status", "time_ms", "error", "class_id", "score", "x1", "y1", "x2", "y2"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for image in bundle["images"]:
            row = {key: image.get(key) for key in fields[:5]}
            for box in image["predictions"] or [None]:
                values = {} if box is None else dict(class_id=box["class_id"], score=box.get("score"),
                    **dict(zip(fields[-4:], box["bbox"])))
                writer.writerow({**row, **values})
