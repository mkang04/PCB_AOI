"""대시보드 데이터 위치와 기록 읽기 (경로·JSON·CSV만 다루고 영상 처리·검출은 하지 않는다).

대시보드는 최종 검사 흐름 A(docs/6-5 5절)를 보여준다: 틀어진 검사 영상 → AKAZE 자동 정합 → 성공하면 정합 영상
모델(aligned_H), 아니면 틀어진 영상 모델(warped_inverse_H) → 상자를 틀어진 좌표로 되돌려 같은 정답으로 채점.
검사 입력·정답은 dataset/DeepPCB-resplit/warped_inverse_H(틀어진 영상 좌표), 모델은 outputs/yolo_resplit_experiment/training/
<모델>/yolo_날짜시간이다. 정합·배정 로직은 tools/yolo_resplit_experiment/4_measure_pipeline_time.py를 그대로 쓴다(worker.py).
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

RESPLIT_ROOT = PROJECT_ROOT / "dataset" / "DeepPCB-resplit"
DEFAULT_DATASET = RESPLIT_ROOT / "warped_inverse_H"   # 검사 입력(틀어진 영상) · 틀어진 좌표 정답 = 흐름 A의 채점 기준
ALIGNED_DATASET = RESPLIT_ROOT / "aligned_H"          # 정합 영상 모델의 데이터셋(해시 확인·자동 정합 기록)
RESPLIT_OUTPUTS = PROJECT_ROOT / "outputs" / "yolo_resplit_experiment"
DEFAULT_RUNS = RESPLIT_OUTPUTS / "training"            # <모델>/yolo_날짜시간 학습 폴더의 상위 폴더
MODEL_VARIANTS = ("aligned_H", "warped_inverse_H")     # 흐름 A의 두 모델 (기본, 예비)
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
                "system": "흐름 A (두 모델 묶음)", "rf": "RF (AKAZE)", "rfdetr": "RF-DETR", "yolo": "YOLO11s", "yolo11s": "YOLO11s",
                "yolov8s": "YOLOv8s", "yolo26s": "YOLO26s"}
GUI_METHODS = ("yolo11s", "yolo")   # 6-3 비교 결과에서 YOLO11s 행 이름 (옛 분할 임계값 대체용)
RESPLIT_VARIANTS = MODEL_VARIANTS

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


# 흐름 A 배정 표시 (검사 칸 설명·로그)
STATUS_TEXT = {"ok": "정합 성공", "review": "정합 검토 판정", "failed": "정합 실패", "no_reference": "기준 영상 없음"}
ROUTE_TEXT = {"aligned_H": "정합 영상 모델", "warped_inverse_H": "틀어진 영상 모델(예비)"}


def route_text(result):
    """예: '정합 성공 → 정합 영상 모델', '정합 실패 → 틀어진 영상 모델(예비)'. 배정 정보가 없으면 빈 글자."""
    route = result.get("route")
    if not route:
        return ""
    status = result.get("status")
    return f"{STATUS_TEXT.get(status, status or '-')} → {ROUTE_TEXT.get(route, route)}"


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


def _saved_predictions(run, manifest):
    """학습 폴더 옆 미리 검출 결과(predictions_날짜시간) 중 데이터셋·가중치 해시가 맞는 가장 최근 것.

    반환: (영상 ID → 검출 기록, 파일, 장치 이름) 또는 ({}, None, None).
    """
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
        items = {i["id"]: i for i in saved.get("images", []) if i.get("status") == "ok"}
        return items, path, hardware.get("gpu") or hardware.get("device") or "-"
    return {}, None, None


def auto_route(aligned_record):
    """자동 정합 판정만으로 모델을 고른다(사람 승인·수동 보정은 무인 검사에서 쓸 수 없으므로 제외).

    정합 기록 경로 …/<ok|review|failed>/<ID>/diagnosis.json의 폴더가 자동 판정이다.
    4_measure_pipeline_time.py가 그 자리에서 다시 정합한 판정·H와 test 224장 모두 같았다.
    반환: (모델 이름, 자동 판정)
    """
    alignment = (aligned_record or {}).get("alignment") or {}
    parts = Path(alignment.get("path") or "").parts
    status = parts[-3] if len(parts) >= 3 else "-"
    ok = alignment.get("method") == "automatic" and status == "ok"
    return ("aligned_H" if ok else "warped_inverse_H"), status


def load_system_cache(runs, manifests):
    """흐름 A를 미리 검출 결과로 재현한 검사 캐시(상자는 틀어진 영상 좌표, 신뢰도 0.05 이상 전부).

    자동 정합 성공 영상은 정합 영상 모델의 결과를 정합 H의 역행렬로 되돌리고, 나머지는 틀어진 영상 모델의 결과를 쓴다.
    test 224장에서 Colab 실측(4_measure_pipeline_time run)과 같은 TP 1450 · FP 22 · FN 59가 나온다.
    반환: (영상 ID → dict(detections, time_ms, device, route, status, time_label), 읽은 파일 목록)
    """
    import numpy as np

    saved, devices, paths = {}, {}, []
    for variant in MODEL_VARIANTS:
        saved[variant], path, devices[variant] = _saved_predictions(runs[variant], manifests[variant])
        if path is not None:
            paths.append(path)
    aligned = {r["id"]: r for r in manifests["aligned_H"]["records"]}
    cache = {}
    for record in manifests["warped_inverse_H"]["records"]:
        if record["split"] not in ("val", "test"):
            continue
        key = record["id"]
        route, status = auto_route(aligned.get(key))
        item = saved[route].get(key)
        if item is None:
            continue
        inverse = np.linalg.inv(np.float64(aligned[key]["alignment"]["H"])) if route == "aligned_H" else None
        boxes = []
        for prediction in item.get("predictions", []):
            bbox = list(prediction["bbox"]) if inverse is None else detection_experiment.transform_box(
                prediction["bbox"], inverse, record["width"], record["height"])
            if bbox is None:
                continue
            class_id = int(prediction["class_id"])
            boxes.append(dict(bbox=bbox, class_id=class_id, score=float(prediction["score"]),
                              class_name=CLASS_NAMES[class_id]))
        cache[key] = dict(detections=boxes, time_ms=float(item.get("time_ms") or 0), time_label="검출",
                          device=f"{devices[route]} (미리 검출)", route=route, status=status)
    return cache, paths


def _scores(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return dict(precision=precision, recall=recall, f1=f1)


def _latest(pattern):
    found = sorted(RESPLIT_OUTPUTS.glob(pattern))
    return found[-1] if found else None


def load_system_result():
    """흐름 A 시스템 평가(2_evaluate_system, system_날짜시간)의 test 결과. 반환: (점수 dict, 폴더) 또는 (None, None)."""
    path = _latest("system_*/summary.json")
    if path is None:
        return None, None
    try:
        summary = read_json(path)
        scores = summary["results"]["test"]["scores"]["system"][str(EVAL_IOU)]
        return dict(threshold=summary.get("confidence"), images=summary["results"]["test"].get("images"),
                    routes=summary["results"]["test"].get("routes"), **scores), path.parent
    except (OSError, ValueError, KeyError):
        return None, None


def load_pipeline_time():
    """흐름 A 처리 시간 실측(4_measure_pipeline_time run, timing_날짜시간). 반환: (summary, 폴더) 또는 (None, None)."""
    path = _latest("timing_*/summary.json")
    if path is None:
        return None, None
    try:
        return read_json(path), path.parent
    except (OSError, ValueError):
        return None, None


def load_resplit_compare():
    """재분할(DeepPCB-resplit) test 카드: 대시보드가 쓰는 흐름 A와 두 모델 각각의 성능.

    두 모델 행은 가장 최근 diff_filter 결과의 필터 전 test 성능(임계값은 val F1 최대), 평균 시간은 YOLO만이다.
    흐름 A 행은 시스템 평가 결과 파일, 평균 시간은 정합을 포함한 처리 시간 실측이다. 반환: 표 dict 또는 None.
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
    system, system_folder = load_system_result()
    timing, timing_folder = load_pipeline_time()
    if system is not None:
        c, location = system["classification"], system.get("location") or {}
        mean_ms = timing["time_ms"]["total_ms"]["mean"] if timing else None
        rows.append(dict(method="system", threshold=system.get("threshold"), f1=c["f1"], precision=c["precision"],
                         recall=c["recall"], tp=c["tp"], fp=c["fp"], fn=c["fn"], location_f1=location.get("f1"),
                         mean_ms=mean_ms))
        folders.append(system_folder.name)
        images = system.get("images") or images
    if timing_folder is not None:
        folders.append(timing_folder.name)
    if not rows:
        return None
    current = "system" if system is not None else "aligned_H"
    routes = (system or {}).get("routes") or {}
    env = (timing or {}).get("environment") or {}
    notes = [f"흐름 A: 자동 정합 성공은 정합 영상 모델, 나머지는 틀어진 영상 모델로 검사해 같은 정답으로 채점"
             f" (시스템 평가 배정 {routes.get('aligned', '-')} + {routes.get('warped', '-')}장, 사람이 승인한 정합 포함)",
             "대시보드는 사람 승인 없이 자동 판정만으로 배정한다(194 + 30장). 이때 test는 TP 1450 · FP 22 · FN 59 (F1 0.973)",
             "평균 시간: 두 모델 행은 YOLO만(Colab T4), 흐름 A 행은 정합부터 좌표 되돌리기까지"
             + (f"({env.get('gpu') or 'CPU'}, OpenCV {env.get('opencv_threads')}스레드)" if env else "") + " · 파일 읽기 제외"]
    # 카드 구성(widgets/compare_view.py): 제목 · 핵심 수치(kpi_method 행) · 기준 한 줄(meta) · 표 · 경고 · 짧은 설명 · 출처
    return dict(kind="current", title=f"현재 검사 흐름 A · 재분할 test {images or '-'}장", badge="사용 중",
                rows=rows, images=images, adopted=(current,), kpi_method=current,
                meta=f"IoU {EVAL_IOU} 이상 · 종류 일치 기준 · 임계값은 val에서 F1이 가장 높은 값 (필터 없음)",
                warning="학습에 쓴 기판의 새 영상으로 잰 성능입니다. 처음 보는 기판에서의 성능은 아래 공식 분할 표를 "
                        "보세요 (docs/6-5 1.3절).",
                notes=notes, details=" · ".join(folders))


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
