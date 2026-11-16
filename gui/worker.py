"""3-x 파이프라인 호출 전용 QThread 워커 (pcb-aoi-gui-design 2.5).

위젯은 건드리지 않고 결과와 로그를 Signal로만 보낸다.
"""

import importlib
import sys
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from . import data

# tools 폴더의 3-x 스크립트는 파일 이름이 숫자로 시작해 파일 이름으로 불러온다.
sys.path.insert(0, str(data.PROJECT_ROOT / "tools"))
defects = importlib.import_module("3-3_akaze_defect_candidates")

# 1.7 오류 안내 문구
MSG_NO_MODEL = "분류 모델이 없습니다. 먼저 분류기를 학습하세요."
MSG_REGISTRATION = "정합에 실패했습니다. 다른 이미지를 선택하세요."
MSG_OTHER = "검사 중 오류가 발생했습니다. 로그를 확인하세요."


def default_options():
    # 설정값은 3-3 스크립트의 기본값을 그대로 쓴다(GUI에 숫자를 직접 쓰지 않음).
    return defects.build_parser().parse_args([])


class _Stopped(Exception):
    pass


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
                    badge=data.registration_badge(record, judgment),
                    template=self._read(record.get("reference_path")),
                    aligned=self._read(aligned_path), aligned_note=aligned_note, gt=gt)

    def _evaluate(self, result, iou):
        if result.get("candidates") is None or not result["gt"]:
            return None
        return defects.evaluate_boxes([c["bbox"] for c in result["candidates"]],
                                      [g[:4] for g in result["gt"]], iou)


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
                                      f"오검출 {evaluation['fp']}개 · 미검출 {evaluation['fn']}개 (IoU ≥ {options.iou})")
            self.progress.emit(100)
            self._check()
            self.done.emit(result)
        except _Stopped:
            pass
        except Exception as exc:  # noqa: BLE001 - 원인을 로그로 남긴다
            self.failed.emit(MSG_OTHER, f"{type(exc).__name__}: {exc}")
