"""대시보드 데이터 위치와 기록 읽기 (경로·JSON·CSV만 다루고 영상 처리·검출은 하지 않는다).

기본 데이터는 정방향 H 재분할 데이터셋(dataset/DeepPCB-resplit/aligned_H: AKAZE H로 정자세로 되돌린 정합 영상)과
그 데이터로 학습한 YOLO11s(outputs/yolo_resplit_experiment/training/aligned_H)다 (docs/6-5).
검출기 비교 결과(6-3)는 옛 분할(DeepPCB-warped-detection) 기준 참고 자료로 읽는다.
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

DEFAULT_DATASET = PROJECT_ROOT / "dataset" / "DeepPCB-resplit" / "aligned_H"   # 정합 영상·정합 좌표 정답
DEFAULT_RUNS = PROJECT_ROOT / "outputs" / "yolo_resplit_experiment" / "training" / "aligned_H"  # 학습 폴더(yolo_날짜시간)
FILTER_DIR = PROJECT_ROOT / "outputs" / "diff_filter_experiment"   # val 임계값 선택 결과(filter_날짜시간)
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
METHOD_NAMES = {"aligned_H": "YOLO11s · 정합 영상", "warped_inverse_H": "YOLO11s · 틀어진 영상",
                "system": "두 모델 묶음", "rf": "RF (AKAZE)", "rfdetr": "RF-DETR", "yolo": "YOLO11s", "yolo11s": "YOLO11s",
                "yolov8s": "YOLOv8s", "yolo26s": "YOLO26s"}
GUI_METHODS = ("yolo11s", "yolo")   # 6-3 비교 결과에서 YOLO11s 행 이름 (옛 분할 임계값 대체용)
RESPLIT_VARIANTS = ("aligned_H", "warped_inverse_H")
# docs/6-5 5절: 정합 성공 영상은 aligned_H 모델, 실패 영상(test 15장)은 warped_inverse_H 모델로 검사해
# 틀어진 좌표 정답으로 채점한 test 224장 결과. 일회성 계산이라 결과 파일이 없어 문서 값을 옮겨 적는다.
RESPLIT_SYSTEM = dict(method="system", threshold=.6, tp=1450, fp=20, fn=59,
                      source="docs/6-5_yolo_resplit_inverse_vs_forward_H.md 5절")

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


def dataset_hash(dataset):
    try:
        return read_json(Path(dataset) / "manifest.json").get("dataset_hash")
    except (OSError, ValueError):
        return None


def gui_threshold(dataset=DEFAULT_DATASET):
    """대시보드 모델(YOLO11s)의 val 선택 임계값. 반환: (임계값, 결과 폴더) 또는 (None, None).

    1) 같은 데이터셋(dataset_hash 일치)의 가장 최근 diff_filter 결과에서 필터 없이 val F1이 가장 높은
       신뢰도(baseline.confidence)를 쓴다.
    2) 없으면 6-3 비교 결과 중 YOLO11s가 들어 있는 가장 최근 것을 쓴다(옛 분할 기준).
    """
    wanted = dataset_hash(dataset)
    for path in sorted(FILTER_DIR.glob("filter_*/summary.json"), reverse=True):
        try:
            summary = read_json(path)
        except (OSError, ValueError):
            continue
        confidence = (summary.get("baseline") or {}).get("confidence")
        if wanted and summary.get("dataset_hash") == wanted and confidence is not None:
            return float(confidence), path.parent
    for folder in reversed(_comparisons()):
        methods = read_json(folder / "comparison.json").get("methods", {})
        for name in GUI_METHODS:
            if methods.get(name, {}).get("threshold") is not None:
                return float(methods[name]["threshold"]), folder
    return None, None


def load_predictions(run, manifest):
    """학습 폴더 옆에 저장된 미리 검출 결과(predictions_날짜시간/predictions.json)를 검사 캐시로 읽는다.

    데이터셋 해시와 가중치 해시가 모두 같은 가장 최근 결과만 쓴다. best.pt가 없는 PC(Colab 학습)에서도
    데이터셋 영상은 이 결과로 바로 볼 수 있다. 반환: (영상 ID → dict(detections, time_ms, device), 파일) 또는 ({}, None).
    """
    if run is None or manifest is None:
        return {}, None
    best = read_json(Path(run) / "summary.json").get("best_sha256")
    for path in sorted(Path(run).parent.glob("predictions_*/predictions.json"), reverse=True):
        try:
            saved = read_json(path)
        except (OSError, ValueError):
            continue
        provenance = saved.get("provenance") or {}
        if saved.get("dataset_hash") != manifest.get("dataset_hash") or provenance.get("weights_sha256") != best:
            continue
        hardware = provenance.get("hardware") or {}
        device = f"{hardware.get('gpu') or hardware.get('device') or '-'} (미리 검출)"
        cache = {}
        for item in saved.get("images", []):
            if item.get("status") != "ok":
                continue
            detections = [dict(bbox=list(p["bbox"]), class_id=int(p["class_id"]), score=float(p["score"]),
                               class_name=CLASS_NAMES[int(p["class_id"])]) for p in item.get("predictions", [])]
            cache[item["id"]] = dict(detections=detections, time_ms=float(item.get("time_ms") or 0), device=device)
        return cache, path
    return {}, None


def _scores(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return dict(precision=precision, recall=recall, f1=f1)


def load_resplit_compare():
    """재분할(DeepPCB-resplit) test 표: 데이터셋마다 가장 최근 diff_filter 결과의 필터 전 test 성능.

    임계값은 val F1 최대(baseline), 평균 시간은 미리 검출 결과(predictions.json)의 test 평균이다.
    두 데이터셋이 다 있으면 docs/6-5 5절의 두 모델 묶음 결과를 덧붙인다. 반환: 표 dict 또는 None.
    """
    found = {}
    for path in sorted(FILTER_DIR.glob("filter_*/summary.json")):
        try:
            summary = read_json(path)
            variant = Path(summary["dataset"]).name
            classification = summary["before"]["test"]["classification"]
        except (OSError, ValueError, KeyError):
            continue
        if variant in RESPLIT_VARIANTS:
            found[variant] = (path.parent, summary, classification)
    rows, images, folders = [], None, []
    for variant in RESPLIT_VARIANTS:
        if variant not in found:
            continue
        folder, summary, c = found[variant]
        folders.append(folder.name)
        times = []
        try:
            saved = read_json(summary["predictions"])
            times = [i["time_ms"] for i in saved["images"] if i.get("split") == "test" and i.get("time_ms")]
            images = len([i for i in saved["images"] if i.get("split") == "test"])
        except (OSError, ValueError, KeyError):
            pass
        rows.append(dict(method=variant, threshold=summary["baseline"]["confidence"], f1=c["f1"],
                         precision=c["precision"], recall=c["recall"], tp=c["tp"], fp=c["fp"], fn=c["fn"],
                         location_f1=None, mean_ms=sum(times) / len(times) if times else None))
    if not rows:
        return None
    if len(rows) == len(RESPLIT_VARIANTS):
        system = RESPLIT_SYSTEM
        rows.append(dict(system, **_scores(system["tp"], system["fp"], system["fn"]), location_f1=None, mean_ms=None))
    # 카드 구성(widgets/compare_view.py): 제목 · 핵심 수치(kpi_method 행) · 기준 한 줄(meta) · 표 · 경고 · 짧은 설명 · 출처
    return dict(kind="current", title=f"현재 대시보드 모델 · 재분할 test {images or '-'}장", badge="사용 중",
                rows=rows, images=images, adopted=("aligned_H",), kpi_method="aligned_H",
                meta=f"IoU {EVAL_IOU} 이상 · 종류 일치 기준 · 임계값은 val 226장에서 F1이 가장 높은 값 (필터 없음)",
                warning="아래 공식 분할 표와 점수를 직접 비교하지 마세요. 처음 보는 기판이 없는 분할이라 더 쉬운 시험입니다 "
                        "(docs/6-5 1.3절).",
                notes=["두 모델 묶음: 정합에 실패한 영상만 틀어진 영상 모델로 검사한 결과 (docs/6-5 5절 값)",
                       "평균 시간: Colab Tesla T4, 파일 읽기 제외"],
                details=" · ".join(folders))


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
            names = " · ".join(METHOD_NAMES.get(r["method"], r["method"]) for r in rows)
            tables.append(dict(kind="reference", folder=folder, rows=rows, images=rows[0].get("images"),
                               title=f"참고 · 공식 분할 test {rows[0].get('images')}장 · {names}", badge=None,
                               adopted=(),
                               kpi_method=None,
                               meta=f"처음 보는 기판 포함 · IoU {EVAL_IOU} 이상 · 종류 일치 기준 · "
                                    "임계값은 val 150장에서 F1이 가장 높은 값 (RF는 없음)",
                               warning=None,
                               notes=["대시보드 모델이 아닌, 공식 분할로 학습한 이전 모델들의 결과입니다",
                                      "평균 시간: 비교를 실행한 PC 기준, 파일 읽기 제외"],
                               details=f"{folder.name} · DeepPCB-warped-detection"))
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
