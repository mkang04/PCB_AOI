"""검사 흐름 A 호출 전용 QThread 워커와 판정 계산 (pcb-aoi-gui-design 2.5).

검사는 tools/yolo_resplit_experiment/4_measure_pipeline_time.py의 inspect(AKAZE 자동 정합 → 모델 선택 →
YOLO → 좌표 되돌리기)를 그대로 부른다. 모델 로드·검출은 6-4_train_yolo.py의 load_detector·detect,
평가는 6-3_compare_detectors.py의 evaluate_image와 3-3의 evaluate_boxes를 쓴다.
위젯은 건드리지 않고 결과와 로그를 Signal로만 보낸다.
"""

import argparse
import importlib
import sys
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
sys.path.insert(0, str(data.PROJECT_ROOT / "tools" / "yolo_resplit_experiment"))
pipeline = importlib.import_module("4_measure_pipeline_time")   # 흐름 A (정합·배정·좌표 되돌리기)

# 1.7 오류 안내 문구
MSG_NO_MODEL = "검출 모델이 없습니다. 먼저 YOLO를 학습하세요."
MSG_NO_PACKAGE = "ultralytics·torch가 설치되지 않았습니다. requirements-yolo.txt로 설치하세요."
MSG_NO_OPENCV = "AKAZE 정합에 opencv-contrib-python 5가 필요합니다. 설치 후 다시 실행하세요."
MSG_IMAGE = "영상을 읽지 못했습니다. 다른 이미지를 선택하세요."
MSG_OTHER = "검사 중 오류가 발생했습니다. 로그를 확인하세요."

# 모델은 한 번만 불러와 검사·집계 워커가 함께 쓴다. 동시에 predict하지 않도록 잠근다.
_LOCK = threading.RLock()
_DETECTORS = {}
_AKAZE = {}


class MissingOpenCV(Exception):
    pass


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


def get_models(context):
    """흐름 A의 두 모델(aligned_H, warped_inverse_H). context = dict(runs, manifests), 모델별 학습 폴더·manifest."""
    return {v: get_detector(context["runs"][v], context["manifests"][v]) for v in data.MODEL_VARIANTS}


def get_akaze():
    """데이터셋을 만든 정합 실행(3-2)과 같은 설정의 AKAZE. 처음 한 번만 만든다."""
    with _LOCK:
        if not _AKAZE:
            factory = getattr(getattr(cv2, "xfeatures2d", None), "AKAZE_create", None)
            if factory is None:
                raise MissingOpenCV("cv2.xfeatures2d.AKAZE_create가 없습니다 (opencv-contrib-python 5 필요)")
            settings = pipeline.registration_settings(pipeline.REGISTRATION)
            _AKAZE.update(detector=factory(threshold=settings["threshold"], max_points=settings["nfeatures"]),
                          options=argparse.Namespace(**settings))
        return _AKAZE


def pipeline_inputs(sample):
    """흐름 A 입력: 검사 영상(틀어진 영상), 기준 temp, 흰 바탕 판정용 원본 test (모두 회색조).

    직접 연 영상은 파일 이름(ID)으로 0-1 라벨을 찾아 기준을 정한다. 못 찾으면 (영상, None, None).
    """
    if sample.record is not None:
        return pipeline.load_inputs(sample.record, pipeline.DATASET, pipeline.ORIGINALS, pipeline.WARPED_LABELS)
    moving = pipeline.read_gray(sample.image)
    label = pipeline.WARPED_LABELS / f"{sample.image.stem}.json"
    if not label.is_file():
        return moving, None, None
    meta = data.read_json(label)
    return (moving, pipeline.read_gray(pipeline.ORIGINALS / meta["src_temp"]),
            pipeline.read_gray(pipeline.ORIGINALS / meta["src_test"]))


def run_pipeline(sample, context):
    """영상 한 장을 흐름 A로 검사한다. 반환: (검사 결과 dict, 기준 temp 또는 None).

    결과: detections(틀어진 영상 좌표, 신뢰도 0.05 이상 전부), time_ms(정합~좌표 되돌리기), route(모델),
    status·reason(자동 정합 판정), H(정합 H, warped → temp, 정합 영상 모델로 갔을 때만).
    """
    models = get_models(context)
    moving, reference, test_image = pipeline_inputs(sample)
    with _LOCK:
        for detector in models.values():
            if not detector["warmed"]:
                detector["model"].predict(np.full((640, 640, 3), 255, np.uint8), imgsz=640,
                                          device=detector["device"], verbose=False)
                detector["warmed"] = True
        # ultralytics를 불러오면 OpenCV가 1스레드가 된다. 정합 기록(3-2)·실측과 같은 기본 스레드로 되돌린다.
        cv2.setNumThreads(pipeline.OPENCV_DEFAULT_THREADS)
        if reference is None:
            detector = models["warped_inverse_H"]
            boxes, time_ms = yolo.detect(detector["model"], cv2.cvtColor(moving, cv2.COLOR_GRAY2BGR), detector["device"])
            route, status, reason, matrix = "warped_inverse_H", "no_reference", "기준 영상을 찾지 못함", None
            times = dict(total_ms=time_ms, registration_ms=0.0)
        else:
            akaze = get_akaze()
            times, route, record, boxes = pipeline.inspect(moving, reference, test_image, akaze["detector"],
                                                           akaze["options"], models, confidence=0)
            status, reason = record["status"], record.get("reason") or ""
            matrix = record.get("H") if route == "aligned_H" else None
    for box in boxes:
        box["class_name"] = data.CLASS_NAMES[box["class_id"]]
    return dict(detections=boxes, time_ms=times["total_ms"], registration_ms=times.get("registration_ms"),
                time_label="정합+검출" if reference is not None else "검출",
                device=models[route]["device_text"], route=route, status=status, reason=reason, H=matrix), reference


def template_from(reference, matrix, shape):
    # 직접 연 영상의 기준 칸: 이번 정합 H의 역행렬로 temp를 검사 영상 좌표에 맞춘다(표시용, 빈 곳 흰색).
    height, width = shape[:2]
    return cv2.warpPerspective(reference, np.linalg.inv(np.float64(matrix)), (width, height),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def error_message(exc):
    if isinstance(exc, MissingOpenCV):
        return MSG_NO_OPENCV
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
    """영상 한 장을 흐름 A로 검사한다(정합 → 모델 선택 → YOLO). cached가 있으면 다시 검사하지 않는다."""

    log = Signal(str, str)          # 단계, 메시지
    progress = Signal(int)
    done = Signal(object)
    failed = Signal(str, str)       # 화면 안내 문구, 자세한 내용

    def __init__(self, sample, context, cached=None):
        super().__init__()
        self.sample, self.context, self.cached = sample, context, cached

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
                if not _DETECTORS:
                    self.log.emit("로드", "YOLO 모델 2개를 불러옵니다 (처음 한 번)")
                self.progress.emit(40)
                self._check()
                cached, reference = run_pipeline(sample, self.context)
                if sample.record is None:
                    # 직접 연 영상: 이번 정합 결과로 기준 칸을 채운다.
                    if cached["H"] is not None:
                        template, template_note = template_from(reference, cached["H"], image.shape), "이번 정합 H로 맞춤"
                    else:
                        template_note = (f"{data.STATUS_TEXT.get(cached['status'], cached['status'])} · 맞추지 않음"
                                         if reference is not None else "파일 이름으로 기준 영상을 찾지 못함")
                self.log.emit("검출", f"{sample.id} {data.route_text(cached)} · 후보 {len(cached['detections'])}개 "
                                     f"(정합 {cached['registration_ms']:.0f} ms · 전체 {cached['time_ms']:.0f} ms · "
                                     f"{cached['device']})")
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

    def __init__(self, samples, context, done_ids):
        super().__init__()
        self.samples = [s for s in samples if s.id not in done_ids]
        self.context, self.total = context, len(samples)
        self.offset = self.total - len(self.samples)

    def run(self):
        failed = 0
        if not self.samples:
            # 모든 영상이 미리 검출 결과로 채워져 있으면 모델을 불러오지 않는다.
            self.progress.emit(self.total, self.total)
            self.finished_all.emit(0)
            return
        try:
            get_models(self.context)
        except Exception as exc:  # noqa: BLE001 - 모델이 없으면 집계도 하지 않는다
            self.log.emit("오류", f"집계 중단: {type(exc).__name__}: {exc}")
            return
        for number, sample in enumerate(self.samples):
            if self.isInterruptionRequested():
                return
            if number % 10 == 0:
                self.progress.emit(self.offset + number, self.total)
            try:
                result, _ = run_pipeline(sample, self.context)
                self.item.emit(sample.id, result)
            except Exception as exc:  # noqa: BLE001 - 한 장 실패로 전체 집계를 멈추지 않는다
                failed += 1
                self.log.emit("오류", f"{sample.id} 집계 실패: {type(exc).__name__}: {exc}")
        self.progress.emit(self.total, self.total)
        self.finished_all.emit(failed)
