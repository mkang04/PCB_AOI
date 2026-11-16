"""3-x 파이프라인 호출 전용 QThread 워커 (pcb-aoi-gui-design 2.5).

위젯은 건드리지 않고 결과와 로그를 Signal로만 보낸다.
"""

import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from . import data

# tools 폴더의 3-x 스크립트는 파일 이름이 숫자로 시작해 파일 이름으로 불러온다.
sys.path.insert(0, str(data.PROJECT_ROOT / "tools"))
defects = importlib.import_module("3-3_akaze_defect_candidates")
# 정합 실패·검토 사유 코드의 한국어 설명(REASONS)을 3-2-1 검토 UI와 같이 쓴다.
review_ui = importlib.import_module("3-2-1_akaze_review_ui")
# 특징점 다시 찾기(KeypointWorker)는 3-2 정합과 같은 함수를 쓴다.
registration = importlib.import_module("3-2_akaze_registration")


def reason_text(reason):
    return review_ui.reason_text(reason) if reason else None


def localized_badge(record, judgment):
    text, state, note = data.registration_badge(record, judgment)
    return text, state, note if note == "수동 판정" else reason_text(note)


def feature_matches(record, aligned_shown):
    """3-2 정합이 diagnosis.json에 저장한 AKAZE 매칭을 기준 칸·정합 칸 좌표로 바꾼다.

    reference: 기준(temp) 좌표, shown: 정합 칸에 보이는 영상의 좌표, inlier: RANSAC 내점 여부(None=추정 전).
    정합 칸이 aligned.png면 검사 영상 좌표를 3-2가 구한 H(warped_to_reference)로 옮기고,
    정합 실패로 정합 전 입력을 보여주면 원래 좌표를 그대로 쓴다. 지역 미세 보정(최대 수 px)은 반영하지 않는다.
    """
    details = record.get("match_details") or []
    if not details:
        return None
    reference = [d["reference"] for d in details]
    inlier = [d.get("inlier") for d in details]
    return dict(reference=reference, shown=to_shown([d["source"] for d in details], record, aligned_shown),
                inlier=inlier, aligned_shown=aligned_shown)


def to_shown(points, record, aligned_shown):
    # 검사 영상(warped) 좌표 → 정합 칸 좌표. aligned.png를 보여줄 때만 3-2의 H를 적용한다.
    points = np.float64(points).reshape(-1, 2)
    matrix = record.get("H")
    if len(points) and aligned_shown and matrix is not None and record.get("H_direction") == "warped_to_reference":
        moved = np.c_[points, np.ones(len(points))] @ np.float64(matrix).T
        points = moved[:, :2] / moved[:, 2:3]
    return points.tolist()

# 1.7 오류 안내 문구
MSG_NO_MODEL = "분류 모델이 없습니다. 먼저 분류기를 학습하세요."
MSG_REGISTRATION = "정합에 실패했습니다. 다른 이미지를 선택하세요."
MSG_OTHER = "검사 중 오류가 발생했습니다. 로그를 확인하세요."


def default_options():
    # 설정값은 3-3 스크립트의 기본값을 그대로 쓴다(GUI에 숫자를 직접 쓰지 않음).
    return defects.build_parser().parse_args([])


class _Stopped(Exception):
    pass


def evaluate_detail(candidates, gt, iou):
    # 3-3 평가 함수로 후보별 판정(일치/오검출)과 미검출 정답을 구한다.
    evaluation = defects.evaluate_boxes([c["bbox"] for c in candidates], [g[:4] for g in gt], iou)
    matched_candidates = {m["candidate_index"] for m in evaluation["matches"]}
    matched_gt = {m["gt_index"] for m in evaluation["matches"]}
    verdicts = {c["index"]: ("일치" if position in matched_candidates else "오검출")
                for position, c in enumerate(candidates)}
    missed = [g for j, g in enumerate(gt) if j not in matched_gt]
    return evaluation, verdicts, missed


def block_reason(record, judgment):
    # [검사 시작]을 쓸 수 없는 이유 (None이면 사용 가능)
    if defects.approved(record, judgment):
        return None
    reason = reason_text(record.get("reason") or record.get("alignment_reason"))
    text = data.registration_badge(record, judgment)[0]
    return f"{text}{f' ({reason})' if reason else ''}. 결함 추출에 쓸 수 없는 정합 결과라 검사할 수 없습니다."


class _BaseWorker(QThread):
    log = Signal(str, str)          # 단계, 메시지
    done = Signal(dict)
    failed = Signal(str, str)       # 화면 안내 문구, 자세한 내용

    def __init__(self, root, sample, reviews):
        super().__init__()
        self.root, self.sample, self.reviews = Path(root), sample, reviews

    def _check(self):
        if self.isInterruptionRequested():
            raise _Stopped

    def _read(self, path):
        if not path or not Path(path).is_file():
            return None
        return defects.read_gray(Path(path))

    def _common(self):
        # 정합 기록, 기준·정합 영상, 정답 라벨
        record = data.read_record(self.root, self.sample)
        judgment = self.reviews.get((self.sample.status, self.sample.id))
        aligned_path = self.sample.folder / "aligned.png"
        aligned_note = None
        if self.sample.status == "failed" or not aligned_path.is_file():
            # 정합 실패 영상은 정합 전 입력(warped_persp0)을 보여준다.
            aligned_path, aligned_note = record.get("moving_path"), "정합 전 입력"
        label = data.gt_label_path(record)
        gt = defects.read_labels(label) if label else []
        return dict(id=self.sample.id, record=record, judgment=judgment,
                    badge=localized_badge(record, judgment), blocked=block_reason(record, judgment),
                    template=self._read(record.get("reference_path")),
                    aligned=self._read(aligned_path), aligned_note=aligned_note, gt=gt,
                    features=feature_matches(record, aligned_note is None))

    def _evaluate(self, result, iou):
        result.update(verdicts={}, missed=[], missed_rows=[])
        if result.get("candidates") is None or not result["gt"]:
            return None
        evaluation, result["verdicts"], result["missed"] = evaluate_detail(result["candidates"], result["gt"], iou)
        # 미검출 정답도 목록에 보여주도록 종류 이름을 붙인다(정답 라벨의 마지막 값이 종류 번호).
        result["missed_rows"] = [dict(bbox=list(g[:4]), class_name=defects.CLASS_NAMES.get(g[4]))
                                 for g in result["missed"]]
        return evaluation


class LoadWorker(_BaseWorker):
    """저장된 정합·결함 결과를 불러온다."""

    def run(self):
        try:
            result = self._common()
            stored = data.stored_defects(self.root, self.sample.id)
            options = default_options()
            result.update(source="저장 결과", options=options, candidates=None, diff=None, inspection=None)
            if stored and stored.get("status") == "processed":
                result.update(candidates=stored["candidates"], diff=self._read(stored["diff_path"]),
                              inspection=self._read(stored["inspection_image_path"]),
                              classified=bool(stored.get("classification_model")))
            elif stored:
                result["skip_reason"] = stored.get("error")
            result["evaluation"] = self._evaluate(result, options.iou)
            self._check()
            self.done.emit(result)
        except _Stopped:
            pass
        except Exception as exc:  # noqa: BLE001 - 원인을 로그로 남긴다
            self.failed.emit(MSG_OTHER, f"{type(exc).__name__}: {exc}")


class InspectWorker(_BaseWorker):
    """저장된 정합 결과에 3-3 결함 추출·분류를 다시 실행한다."""

    progress = Signal(int)

    def run(self):
        try:
            sid = self.sample.id
            self.log.emit("로드", f"{sid} 정합 기록과 영상을 불러옵니다")
            result = self._common()
            record, judgment = result["record"], result["judgment"]
            self.progress.emit(15)
            self._check()

            if not defects.approved(record, judgment):
                reason = record.get("reason") or record.get("alignment_reason") or record.get("status")
                self.failed.emit(MSG_REGISTRATION, f"{sid} 정합 결과를 검사에 쓸 수 없습니다 ({reason})")
                return
            if record.get("config", {}).get("reference") != "temp":
                raise ValueError("템플릿(temp) 기준 정합만 지원합니다")
            template, aligned, valid, image_path, source = defects.load_defect_inputs(record, self.sample.folder)
            inliers, matches = record.get("inliers"), record.get("matches")
            ratio = f", inlier {inliers}/{matches}" if inliers is not None and matches else ""
            self.log.emit("정합", f"저장된 AKAZE 정합 사용 ({result['badge'][0]}{ratio})")
            self.progress.emit(35)
            self._check()

            options = default_options()
            model_path = data.classifier_path(self.root, options.classifier)
            if not model_path.is_file():
                self.failed.emit(MSG_NO_MODEL, f"분류 모델 파일 없음: {model_path}")
                return
            model = defects.load_classifier(model_path)
            diff, _, _, candidates = defects.detect_defects(template, aligned, valid, options, model)
            self.log.emit("추출", f"결함 후보 {len(candidates)}개 (차영상 임계값 {options.diff_threshold}, "
                                  f"최소 면적 {options.min_area}px, 분류 후 background 제외)")
            self.progress.emit(80)
            self._check()

            result.update(source="이번 검사", options=options, candidates=candidates, diff=diff,
                          inspection=aligned, classified=True, inspection_source=source)
            evaluation = self._evaluate(result, options.iou)
            result["evaluation"] = evaluation
            if evaluation:
                self.log.emit("평가", f"정답 {len(result['gt'])}개 · 일치 {evaluation['tp']}개 · "
                                      f"오검출 {evaluation['fp']}개 · 미검출 {evaluation['fn']}개 "
                                      f"(겹침 비율 IoU {options.iou} 이상이면 일치)")
            self.progress.emit(100)
            self._check()
            self.done.emit(result)
        except _Stopped:
            pass
        except Exception as exc:  # noqa: BLE001 - 원인을 로그로 남긴다
            self.failed.emit(MSG_OTHER, f"{type(exc).__name__}: {exc}")


class IndexWorker(QThread):
    """영상 목록 필터용으로 모든 영상의 정합 판정과 오검출·미검출 개수를 미리 집계한다."""

    done = Signal(dict)       # id → dict(badge, fp, fn, blocked)
    log = Signal(str, str)
    progress = Signal(int, int)   # 처리한 장 수, 전체 장 수

    def __init__(self, root, samples, reviews):
        super().__init__()
        self.root, self.samples, self.reviews = Path(root), list(samples), reviews

    def run(self):
        iou = default_options().iou
        summary, failed = {}, 0
        for number, sample in enumerate(self.samples):
            if self.isInterruptionRequested():
                return
            if number % 25 == 0:
                self.progress.emit(number, len(self.samples))
            try:
                record = data.read_record(self.root, sample)
                judgment = self.reviews.get((sample.status, sample.id))
                item = dict(badge=localized_badge(record, judgment), fp=0, fn=0,
                            blocked=block_reason(record, judgment))
                stored = data.stored_defects(self.root, sample.id)
                label = data.gt_label_path(record)
                if stored and stored.get("status") == "processed" and label:
                    evaluation = evaluate_detail(stored["candidates"], defects.read_labels(label), iou)[0]
                    item.update(fp=evaluation["fp"], fn=evaluation["fn"])
                summary[sample.id] = item
            except Exception as exc:  # noqa: BLE001 - 한 장 실패로 전체 집계를 멈추지 않는다
                failed += 1
                self.log.emit("오류", f"{sample.id} 집계 실패: {type(exc).__name__}: {exc}")
        suspect = sum(1 for s in summary.values() if s["fp"] or s["fn"])
        self.log.emit("평가", f"영상 {len(summary)}장 집계 완료 · 오검출·미검출 있는 영상 {suspect}장"
                              + (f" · 집계 실패 {failed}장" if failed else ""))
        self.done.emit(summary)


class KeypointWorker(QThread):
    """매칭되지 않은 특징점까지 보이도록 3-2와 같은 AKAZE 설정으로 두 영상의 특징점을 다시 찾는다.

    diagnosis.json에는 매칭된 점만 저장되므로, 3-2가 쓰는 extract_features(1-1의 extract)와
    기록된 설정(threshold, nfeatures)을 그대로 쓴다. 영상 한 장에 1초 안팎이라 [특징점]을 켤 때만 돈다.
    """

    done = Signal(str, dict)        # 영상 ID, dict(reference=[...], shown=[...])
    failed = Signal(str, str)       # 영상 ID, 자세한 내용

    def __init__(self, result):
        super().__init__()
        self.result = result

    def run(self):
        sample_id, record = self.result["id"], self.result["record"]
        try:
            config = record.get("config") or {}
            factory = getattr(getattr(cv2, "xfeatures2d", None), "AKAZE_create", None)
            if factory is None:
                raise ValueError("OpenCV contrib의 xfeatures2d.AKAZE_create가 없습니다")
            detector = factory(threshold=float(config["threshold"]), max_points=int(config["nfeatures"]))
            moving = registration.imread_gray(record["moving_path"])
            reference = registration.imread_gray(record["reference_path"])
            cv2.setRNGSeed(0)
            kr, _ = registration.extract_features(reference, detector)
            km, _ = registration.extract_features(moving, detector)
            # 이미 매칭으로 그리는 점은 빼고 매칭되지 않은 점만 보낸다.
            details = record.get("match_details") or []
            matched_ref = {tuple(d["reference"]) for d in details}
            matched_src = {tuple(d["source"]) for d in details}
            aligned_shown = self.result.get("aligned_note") is None
            self.done.emit(sample_id, dict(
                reference=[k.pt for k in kr if tuple(k.pt) not in matched_ref],
                shown=to_shown([k.pt for k in km if tuple(k.pt) not in matched_src], record, aligned_shown),
                total=(len(kr), len(km))))
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
            self.failed.emit(sample_id, f"{type(exc).__name__}: {exc}")
