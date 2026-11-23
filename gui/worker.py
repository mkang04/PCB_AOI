"""YOLO 검출 호출 전용 QThread 워커와 판정 계산 (pcb-aoi-gui-design 2.5).

검출은 6-4_train_yolo.py의 load_detector·detect, 평가는 6-3_compare_detectors.py의 evaluate_image와
3-3의 evaluate_boxes를 그대로 쓴다. 위젯은 건드리지 않고 결과와 로그를 Signal로만 보낸다.
"""

import importlib
import threading
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from . import data

# tools 폴더의 스크립트는 파일 이름이 숫자로 시작해 파일 이름으로 불러온다(data.py가 sys.path에 tools를 넣는다).
yolo = importlib.import_module("6-4_train_yolo")
compare = importlib.import_module("6-3_compare_detectors")
boxes_eval = compare.evaluation   # 3-3_akaze_defect_candidates (evaluate_boxes)

# 1.7 오류 안내 문구
MSG_NO_MODEL = "검출 모델이 없습니다. 먼저 YOLO를 학습하세요."
MSG_NO_PACKAGE = "ultralytics·torch가 설치되지 않았습니다. requirements-yolo.txt로 설치하세요."
MSG_IMAGE = "영상을 읽지 못했습니다. 다른 이미지를 선택하세요."
MSG_OTHER = "검사 중 오류가 발생했습니다. 로그를 확인하세요."

# 모델은 한 번만 불러와 검사·집계 워커가 함께 쓴다. 동시에 predict하지 않도록 잠근다.
_LOCK = threading.RLock()
_DETECTORS = {}


class _Stopped(Exception):
    pass


def get_detector(run, manifest):
    """학습 폴더의 검출 모델: dict(model, metadata, weights, device, device_text). 처음 한 번만 불러온다."""
    with _LOCK:
        key = str(Path(run).resolve())
        if key not in _DETECTORS:
            model, metadata, weights, device = yolo.load_detector(Path(run), manifest)
            if device == 0:
                import torch
                device_text = torch.cuda.get_device_name(0)
            else:
                device_text = "CPU"
            _DETECTORS[key] = dict(model=model, metadata=metadata, weights=weights, device=device,
                                   device_text=device_text, warmed=False)
        return _DETECTORS[key]


def run_detection(detector, image):
    """영상 한 장 검출: (BBox 목록, 처리 시간 ms). 첫 호출의 준비 비용은 시간에서 뺀다(6-4 predict와 같음)."""
    with _LOCK:
        if not detector["warmed"]:
            yolo.detect(detector["model"], image, detector["device"])
            detector["warmed"] = True
        boxes, time_ms = yolo.detect(detector["model"], image, detector["device"])
    for box in boxes:
        box["class_name"] = data.CLASS_NAMES[box["class_id"]]
    return boxes, time_ms


def error_message(exc):
    if isinstance(exc, ImportError):
        return MSG_NO_PACKAGE
    if isinstance(exc, FileNotFoundError):
        return MSG_NO_MODEL
    return MSG_OTHER


def read_template(sample, shape):
    """기준(temp) 영상을 검사 영상 좌표로 옮긴다(표시용). 데이터셋이 검사 영상에 쓴 H를 그대로 적용한다."""
    record = sample.record
    if record is None:
        return None, None
    path = data.template_path(record)
    if not path.is_file():
        return None, "DeepPCB 원본 없음"
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None, "읽기 실패"
    height, width = shape[:2]
    # 0-1_make_warped.py와 같이 빈 영역은 기판 흰색(255)으로 채운다.
    warped = cv2.warpPerspective(image, np.float64(record["H"]), (width, height),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return warped, "검사 좌표로 맞춤"


def _bgr(hex_color):
    value = hex_color.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (4, 2, 0))


def overlay_image(template, inspection, temp_only, test_only, dark=128):
    """기준·검사 영상 겹쳐 보기(표시용 BGR). 두 영상 모두 이진 영상이라 어두운 픽셀(배선)을 비교한다.

    둘 다 배선: 진한 회색 / 기준에만 배선: temp_only 색 / 검사에만 배선: test_only 색 / 둘 다 바탕: 흰색
    """
    test = cv2.cvtColor(inspection, cv2.COLOR_BGR2GRAY) if inspection.ndim == 3 else inspection
    t_dark, s_dark = template < dark, test < dark
    out = np.full((*test.shape, 3), 255, np.uint8)
    out[t_dark & s_dark] = (60, 60, 60)
    out[t_dark & ~s_dark] = _bgr(temp_only)
    out[~t_dark & s_dark] = _bgr(test_only)
    return out


THUMB_SIZE = 128        # 오류 모아보기 썸네일 한 변(px)
THUMB_CONTEXT = 3.0     # BBox 긴 변 대비 잘라낼 범위 (검사 칸 확대와 같은 3배)
THUMB_MIN = 48.0        # 잘라낼 범위의 최소 한 변(px), 아주 작은 결함도 주변 배선이 보이게 한다


def crop_thumb(image, bbox):
    """BBox 주변을 정사각형으로 잘라 THUMB_SIZE로 맞춘다. 반환: (썸네일, 썸네일 좌표의 BBox)."""
    x1, y1, x2, y2 = bbox[:4]
    side = int(round(max(max(x2 - x1, y2 - y1) * THUMB_CONTEXT, THUMB_MIN)))
    left, top = int(round((x1 + x2 - side) / 2)), int(round((y1 + y2 - side) / 2))
    # 영상 밖으로 나가는 부분은 기판 흰색으로 채운다.
    padded = cv2.copyMakeBorder(image, side, side, side, side, cv2.BORDER_CONSTANT, value=255)
    crop = padded[top + side: top + 2 * side, left + side: left + 2 * side]
    scale = THUMB_SIZE / side
    # 줄일 때는 부드럽게, 키울 때는 픽셀 경계가 보이게(결함 모양 확인용)
    thumb = cv2.resize(crop, (THUMB_SIZE, THUMB_SIZE),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
    return thumb, [(x1 - left) * scale, (y1 - top) * scale, (x2 - left) * scale, (y2 - top) * scale]


def judge(detections, gt, threshold, iou=data.EVAL_IOU):
    """임계값을 적용해 최종 결함과 판정을 구한다(메인 스레드에서 임계값을 바꿀 때마다 다시 계산).

    반환 dict:
      final   : 신뢰도 ≥ 임계값 BBox (신뢰도 내림차순, index = 목록 번호 - 1)
      low     : 임계값 미만 BBox
      verdicts: final index → 일치 / 종류 오류 / 오검출 (정답이 없으면 빈 dict)
      missed  : 같은 종류로 짝지어지지 않은 정답 [x1, y1, x2, y2, class_id]
      evaluation: 6-3 evaluate_image의 classification(tp·fp·fn·precision·recall·f1) 또는 None
    """
    ordered = sorted(detections, key=lambda d: -d["score"])
    final = [dict(d, index=i) for i, d in enumerate(d for d in ordered if d["score"] >= threshold)]
    low = [d for d in ordered if d["score"] < threshold]
    result = dict(final=final, low=low, verdicts={}, missed=[], evaluation=None)
    if gt is None:
        return result
    truth = [dict(bbox=g[:4], class_id=int(g[4])) for g in gt]
    # 집계 숫자는 6-3 비교와 똑같이 evaluate_image(클래스 일치, IoU 0.3)로 구한다.
    result["evaluation"] = compare.evaluate_image(final, truth, iou)["classification"]
    # 후보별 판정: 종류마다 3-3 evaluate_boxes로 짝을 짓는다(evaluate_image 내부와 같은 방식).
    matched_final, matched_gt = set(), set()
    for class_id in range(len(data.CLASS_NAMES)):
        f_idx = [i for i, d in enumerate(final) if d["class_id"] == class_id]
        g_idx = [j for j, g in enumerate(truth) if g["class_id"] == class_id]
        counts = boxes_eval.evaluate_boxes([final[i]["bbox"] for i in f_idx], [truth[j]["bbox"] for j in g_idx], iou)
        for match in counts["matches"]:
            matched_final.add(f_idx[match["candidate_index"]])
            matched_gt.add(g_idx[match["gt_index"]])
    # 남은 후보 중 위치는 남은 정답과 맞는 것은 '종류 오류'(클래스 일치 기준으로는 오검출)로 구분한다.
    rest_f = [i for i in range(len(final)) if i not in matched_final]
    rest_g = [j for j in range(len(truth)) if j not in matched_gt]
    located = boxes_eval.evaluate_boxes([final[i]["bbox"] for i in rest_f], [truth[j]["bbox"] for j in rest_g], iou)
    wrong_kind = {rest_f[m["candidate_index"]] for m in located["matches"]}
    for i, box in enumerate(final):
        result["verdicts"][box["index"]] = ("일치" if i in matched_final else
                                            "종류 오류" if i in wrong_kind else "오검출")
    result["missed"] = [gt[j] for j in rest_g]
    if len(matched_final) != result["evaluation"]["tp"]:
        raise RuntimeError("판정 개수가 6-3 평가와 다릅니다")
    return result


def suspect_counts(detections, gt, threshold):
    # 필터용: (오검출 수, 미검출 수). 종류 오류도 클래스 일치 기준 오검출에 포함한다.
    evaluation = judge(detections, gt, threshold)["evaluation"]
    return (evaluation["fp"], evaluation["fn"]) if evaluation else (0, 0)


def collect_errors(samples, cache, threshold):
    """오류 모아보기 항목: 검출해 둔 영상의 오검출·종류 오류·미검출 (정답이 있는 영상만).

    key는 결과 패널 목록과 같은 선택 값(결함 index, 미검출은 -(순번+1))이다.
    """
    items = []
    for sample in samples:
        cached = cache.get(sample.id)
        if cached is None or sample.record is None:
            continue
        judged = judge(cached["detections"], data.truth_boxes(sample.record), threshold)
        for box in judged["final"]:
            verdict = judged["verdicts"].get(box["index"])
            if verdict in ("오검출", "종류 오류"):
                items.append(dict(id=sample.id, split=sample.split, image=sample.image, kind=verdict,
                                  class_name=box["class_name"], score=box["score"], bbox=box["bbox"], key=box["index"]))
        for j, missed in enumerate(judged["missed"]):
            items.append(dict(id=sample.id, split=sample.split, image=sample.image, kind="미검출",
                              class_name=data.CLASS_NAMES[int(missed[4])], score=None, bbox=list(missed[:4]),
                              key=-(j + 1)))
    return items


def thumb_key(item):
    return item["id"], item["kind"], tuple(round(v, 1) for v in item["bbox"])


class ThumbWorker(QThread):
    """오류 모아보기 썸네일을 만든다(영상마다 한 번만 읽는다). 결과는 numpy로 보내고 화면 변환은 메인 스레드가 한다."""

    done = Signal(object)           # thumb_key → (썸네일, 썸네일 좌표 BBox)
    progress = Signal(int, int)

    def __init__(self, items):
        super().__init__()
        self.items = items

    def run(self):
        by_image, result = {}, {}
        for item in self.items:
            by_image.setdefault(item["image"], []).append(item)
        for number, (path, items) in enumerate(by_image.items()):
            if self.isInterruptionRequested():
                return
            if number % 20 == 0:
                self.progress.emit(number, len(by_image))
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            for item in items:
                result[thumb_key(item)] = crop_thumb(image, item["bbox"])
        self.done.emit(result)


class InspectWorker(QThread):
    """영상 한 장을 불러와 YOLO로 검출한다. cached가 있으면 다시 검출하지 않는다."""

    log = Signal(str, str)          # 단계, 메시지
    progress = Signal(int)
    done = Signal(object)
    failed = Signal(str, str)       # 화면 안내 문구, 자세한 내용

    def __init__(self, sample, run, manifest, cached=None):
        super().__init__()
        self.sample, self.run_dir, self.manifest, self.cached = sample, run, manifest, cached

    def _check(self):
        if self.isInterruptionRequested():
            raise _Stopped

    def run(self):
        sample = self.sample
        try:
            image = yolo.read_image(sample.image)
            self.progress.emit(20)
            template, template_note = read_template(sample, image.shape)
            gt = data.truth_boxes(sample.record) if sample.record is not None else None
            self._check()
            if self.cached is None:
                fresh = not _DETECTORS
                if fresh:
                    self.log.emit("로드", "YOLO 모델을 불러옵니다 (처음 한 번)")
                detector = get_detector(self.run_dir, self.manifest)
                if fresh:
                    self.log.emit("로드", f"모델 {Path(detector['metadata']['model']).stem} · "
                                         f"{self.run_dir.name} · 장치 {detector['device_text']}")
                self.progress.emit(50)
                self._check()
                detections, time_ms = run_detection(detector, image)
                cached = dict(detections=detections, time_ms=time_ms, device=detector["device_text"])
                self.log.emit("검출", f"{sample.id} 후보 {len(detections)}개 (신뢰도 {yolo.MINIMUM_SCORE} 이상, "
                                     f"{time_ms:.0f} ms · {detector['device_text']})")
            else:
                cached = self.cached
            self.progress.emit(100)
            self._check()
            self.done.emit(dict(id=sample.id, sample=sample, inspection=image, template=template,
                                template_note=template_note, gt=gt, **cached))
        except _Stopped:
            pass
        except ValueError as exc:
            self.failed.emit(MSG_IMAGE if "이미지를 읽지" in str(exc) else MSG_OTHER, f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001 - 원인을 로그로 남긴다
            self.failed.emit(error_message(exc), f"{type(exc).__name__}: {exc}")


class IndexWorker(QThread):
    """필터(오검출·미검출 있음)와 빠른 이동을 위해 모든 영상을 백그라운드로 미리 검출한다."""

    item = Signal(str, object)        # 영상 ID, dict(detections, time_ms, device)
    progress = Signal(int, int)     # 처리한 장 수, 전체 장 수
    log = Signal(str, str)
    finished_all = Signal(int)      # 실패한 장 수

    def __init__(self, samples, run, manifest, done_ids):
        super().__init__()
        self.samples = [s for s in samples if s.id not in done_ids]
        self.run_dir, self.manifest, self.total = run, manifest, len(samples)
        self.offset = self.total - len(self.samples)

    def run(self):
        failed = 0
        if not self.samples:
            # 모든 영상이 미리 검출 결과로 채워져 있으면 모델을 불러오지 않는다.
            self.progress.emit(self.total, self.total)
            self.finished_all.emit(0)
            return
        try:
            detector = get_detector(self.run_dir, self.manifest)
        except Exception as exc:  # noqa: BLE001 - 모델이 없으면 집계도 하지 않는다
            self.log.emit("오류", f"집계 중단: {type(exc).__name__}: {exc}")
            return
        for number, sample in enumerate(self.samples):
            if self.isInterruptionRequested():
                return
            if number % 10 == 0:
                self.progress.emit(self.offset + number, self.total)
            try:
                detections, time_ms = run_detection(detector, yolo.read_image(sample.image))
                self.item.emit(sample.id, dict(detections=detections, time_ms=time_ms, device=detector["device_text"]))
            except Exception as exc:  # noqa: BLE001 - 한 장 실패로 전체 집계를 멈추지 않는다
                failed += 1
                self.log.emit("오류", f"{sample.id} 집계 실패: {type(exc).__name__}: {exc}")
        self.progress.emit(self.total, self.total)
        self.finished_all.emit(failed)
