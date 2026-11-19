"""대시보드 데이터 위치와 기록 읽기 (경로·JSON·CSV만 다루고 영상 처리·검출은 하지 않는다).

검출 데이터셋(4-0이 만든 DeepPCB-warped-detection), YOLO 학습 결과(6-4), 검출기 비교 결과(6-3)를 읽는다.
"""

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 실행 시각별 결과 폴더 고르기·manifest 읽기는 tools/의 공통 모듈을 쓴다.
sys.path.insert(0, str(PROJECT_ROOT / "tools"))
import detection_experiment  # noqa: E402

DEFAULT_DATASET = detection_experiment.DATASET          # dataset/DeepPCB-warped-detection
DEFAULT_RUNS = PROJECT_ROOT / "outputs" / "yolo"        # 6-4 YOLO11s 학습 폴더(yolo_날짜시간)
COMPARISON_DIR = PROJECT_ROOT / "outputs" / "detector_comparison"
TEMPLATE_ROOT = PROJECT_ROOT / "dataset" / "DeepPCB" / "PCBData"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dashboard"
CLASS_NAMES = detection_experiment.CLASS_NAMES          # YOLO class_id 0~5 순서
EVAL_IOU = .3                                           # 6-3 비교의 주 지표와 같은 IoU 기준(클래스 일치)

# 검사 이미지 필터: (표시 이름, 조건 키). 데이터셋 분할 이름 또는 suspect(오검출·미검출 있음)·file(직접 연 영상)
FILTERS = [("test 전체", "test"), ("val 전체", "val"), ("오검출·미검출 있음", "suspect"), ("직접 연 영상", "file")]
SPLIT_TEXT = {"test": "test", "val": "val", "file": "직접 연 영상"}

# 결함 종류 한글 이름 (1.9)
KIND_KO = {"open": "단선", "short": "합선", "mousebite": "마우스바이트",
           "spur": "돌기", "copper": "잔동", "pin-hole": "핀홀"}

# 비교 결과의 방법 이름 → 표시 이름 (method "yolo"는 버전 구분 전 비교의 YOLO11s)
METHOD_NAMES = {"rf": "RF (AKAZE)", "rfdetr": "RF-DETR", "yolo": "YOLO11s", "yolo11s": "YOLO11s",
                "yolov8s": "YOLOv8s", "yolo26s": "YOLO26s"}
GUI_METHODS = ("yolo11s", "yolo")   # 대시보드가 쓰는 모델의 비교 결과 이름

# 모델 비교 표에 보여줄 열: (summary.csv 열, 표 제목, 형식)
COMPARE_COLUMNS = [
    ("method", "모델", "method"),
    ("threshold", "임계값", "float2"),
    ("f1", "F1", "float3"),
    ("precision", "정밀도", "float3"),
    ("recall", "재현율", "float3"),
    ("tp", "일치", "int"),
    ("fp", "오검출", "int"),
    ("fn", "미검출", "int"),
    ("location_f1", "위치만\nF1", "float3"),
    ("mean_ms", "평균\n시간(ms)", "float1"),
]


@dataclass(frozen=True)
class Sample:
    id: str
    split: str            # test, val, file(직접 연 영상)
    image: Path
    record: dict | None   # manifest 기록 (직접 연 영상은 None)


def kind_text(box):
    name = box.get("class_name")
    if not name:
        return "-"
    return f"{name} ({KIND_KO.get(name, name)})"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_samples(dataset):
    """검출 데이터셋의 val·test 영상 목록. 반환: (manifest, Sample 목록)."""
    # 파일 해시 검사(1,500장)는 6-4·6-3이 하므로 대시보드는 열 때 기다리지 않도록 건너뛴다.
    manifest = detection_experiment.load_manifest(Path(dataset), verify_files=False)
    samples = [Sample(r["id"], r["split"], Path(dataset) / r["image"], r)
               for r in manifest["records"] if r["split"] in ("val", "test")]
    return manifest, sorted(samples, key=lambda s: s.id)


def file_sample(path):
    path = Path(path)
    return Sample(path.stem, "file", path, None)


def template_path(record):
    # DeepPCB 원본 기준 영상: PCBData/group00041/00041/00041000_temp.jpg
    group = record.get("group", "")
    return TEMPLATE_ROOT / group / group.removeprefix("group") / f"{record['id']}_temp.jpg"


def truth_boxes(record):
    # 정답: [x1, y1, x2, y2, class_id(0~5)] (검사 영상 좌표)
    return [[*t["bbox"], t["class_id"]] for t in (record or {}).get("truth", [])]


def _comparisons():
    # 6-3 compare 결과 폴더(comparison.json이 있는 폴더)를 시작 시각 순으로
    found = []
    for path in COMPARISON_DIR.glob("*/comparison.json"):
        try:
            found.append((read_json(path).get("started_at", ""), path.parent))
        except (OSError, ValueError):
            continue
    return [folder for _, folder in sorted(found)]


def gui_threshold():
    """대시보드 모델(YOLO11s)의 val 선택 임계값. 반환: (임계값, 비교 폴더) 또는 (None, None).

    가장 최근 비교 결과 중 YOLO11s가 들어 있는 것을 쓴다(6-3이 val F1 최대로 고른 값).
    """
    for folder in reversed(_comparisons()):
        methods = read_json(folder / "comparison.json").get("methods", {})
        for name in GUI_METHODS:
            if methods.get(name, {}).get("threshold") is not None:
                return float(methods[name]["threshold"]), folder
    return None, None


def load_compare():
    """모델 비교 표: 비교 결과마다 test 전체·IoU 0.3 행(summary.csv). 오래된 것부터."""
    tables = []
    for folder in _comparisons():
        path = folder / "summary.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [r for r in csv.DictReader(handle) if r["scope"] == "test_all" and float(r["iou"]) == EVAL_IOU]
        if rows:
            tables.append(dict(folder=folder, rows=rows, images=rows[0].get("images")))
    return tables


def format_value(value, kind):
    if value in (None, ""):
        return "-"
    try:
        if kind == "int":
            return f"{int(float(value)):,}"
        if kind == "float1":
            return f"{float(value):.1f}"
        if kind == "float2":
            return f"{float(value):.2f}"
        if kind == "float3":
            return f"{float(value):.3f}"
        if kind == "method":
            return METHOD_NAMES.get(value, value)
    except ValueError:
        pass
    return str(value)
