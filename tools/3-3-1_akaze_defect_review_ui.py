"""결함 후보 검토 GUI.

실행: python tools/3-3-1_akaze_defect_review_ui.py
python tools/3-3-1_akaze_defect_review_ui.py --split test
기본은 최신 완료 실행이며, --root로 특정 실행 폴더를 지정할 수 있다.
W/S=이전·다음 이미지, A/D=이전·다음 모드. 휠=확대/축소, 드래그=이동.
기존 정합 리뷰의 ImageView와 글꼴·경로 처리를 재사용한다.
"""

import argparse
import importlib
from html import escape
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QEvent, QTimer
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
    QLabel, QSplitter, QListWidget, QListWidgetItem, QComboBox, QTextBrowser, QMessageBox)

from run_paths import latest_run

review_ui = importlib.import_module("3-2-1_akaze_review_ui")
# 분류기 파일 이름 앞에 번호가 붙어 있어 파일 이름으로 불러온다.
_classifier = importlib.import_module("3-3-2_akaze_roi_classifier")
CLASS_NAMES, read_labels = _classifier.CLASS_NAMES, _classifier.read_labels
ImageView, configure_font, portable_path = review_ui.ImageView, review_ui.configure_font, review_ui.portable_path
candidates = importlib.import_module("3-3_akaze_defect_candidates")
ROOT, read_gray = candidates.ROOT, candidates.read_gray

CLASS_NAMES_KO = {"background": "배경", "open": "단선", "short": "합선",
                  "mousebite": "마우스바이트", "spur": "돌기", "copper": "잔동", "pin-hole": "핀홀"}


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def comparison_images(template, image, candidates, truth, matches):
    left = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
    right = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    hit_candidates = {m["candidate_index"] for m in matches}
    for i, box in enumerate(truth):
        x1, y1, x2, y2 = box
        color = (0, 0, 230)
        for canvas in (left, right):
            cv2.rectangle(canvas, (x1, y1), (x2-1, y2-1), color, 3)
            overlap = max((box_iou(box, c["bbox"]) for c in candidates), default=0.0)
            cv2.putText(canvas, f"IoU {overlap:.2f}", (x1, max(20, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
    for i, candidate in enumerate(candidates):
        x1, y1, x2, y2 = candidate["bbox"]
        color = (0, 175, 0) if i in hit_candidates else (0, 220, 255)
        cv2.rectangle(right, (x1, y1), (x2-1, y2-1), color, 3)
        if candidate.get("class_name"):
            cv2.putText(right, candidate["class_name"], (x1, min(right.shape[0]-2, y2+16)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2, cv2.LINE_AA)
    canvas = np.full((max(left.shape[0], right.shape[0]), left.shape[1]+right.shape[1]+12, 3), 245, np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    canvas[:right.shape[0], left.shape[1]+12:] = right
    return canvas


def percent(value):
    return f"{100*value:.2f}%" if value is not None else "미정의"


class DefectReviewWindow(QMainWindow):
    def __init__(self, root):
        super().__init__()
        self.root = root
        self.current = None
        report = json.loads((root / "evaluation.json").read_text(encoding="utf-8-sig"))
        self.evaluations = {r["id"]: r for r in report["images"]}
        self.excluded = {r["id"]: r for r in report["excluded"]}
        self.records = {r["id"]: r for r in json.loads((root / "summary.json").read_text(encoding="utf-8-sig"))["records"]}
        self.setWindowTitle("PCB 결함 후보 비교 · BBox / Precision / Recall / F1")
        self.resize(1600, 920)
        splitter = QSplitter(Qt.Horizontal)
        self.setCentralWidget(splitter)
        left = QWidget()
        layout = QVBoxLayout(left)
        layout.addWidget(QLabel("이미지 목록 · W 이전 / S 다음"))
        self.filter = QComboBox()
        self.filter.addItems(["전체", "FP 또는 FN 있음", "평가 정상 (FP/FN 0)", "평가 제외"])
        layout.addWidget(self.filter)
        self.items = QListWidget()
        layout.addWidget(self.items)
        self.position = QLabel()
        layout.addWidget(self.position)
        splitter.addWidget(left)
        center = QWidget()
        layout = QVBoxLayout(center)
        self.mode = QComboBox()
        self.mode.addItems(["BBox 비교", "정합 overlay", "차영상", "이진 마스크"])
        layout.addWidget(self.mode)
        legend = QLabel("왼쪽: 템플릿 + 정답 / 오른쪽: 정합 영상 + 정답·후보\n"
                        "빨강=정답 · 노랑=오탐(FP) · 초록=정답 매칭(TP) · 빨강 글씨=후보와 최대 IoU\n"
                        "W/S 이미지 이동 · A/D 모드 이동 · 휠 확대·축소 / 드래그 이동")
        legend.setWordWrap(True)
        layout.addWidget(legend)
        self.view = ImageView()
        layout.addWidget(self.view, 1)
        self.caption = QLabel()
        self.caption.setWordWrap(True)
        layout.addWidget(self.caption)
        splitter.addWidget(center)
        right = QWidget()
        layout = QVBoxLayout(right)
        overall = QLabel(f"전체 평가 {report['evaluated_images']}장 / 제외 {report['excluded_images']}장\n"
                         f"정밀도 {percent(report['precision'])} · 재현율 {percent(report['recall'])}\n"
                         f"F1 {percent(report['f1'])} · IoU ≥ {report['iou_threshold']}")
        overall.setWordWrap(True)
        overall.setStyleSheet("background:#e9ddcc; color:#51402f; border:1px solid #cebaa0; "
                             "border-radius:8px; padding:14px; font-weight:600;")
        layout.addWidget(overall)
        self.info = QTextBrowser()
        self.info.setStyleSheet("QTextBrowser {background:#fcf8f1; color:#514537; "
                                "border:1px solid #dccdb9; border-radius:8px; padding:12px;} "
                                "QScrollBar:vertical {background:#f2eadf; width:9px; border:0;} "
                                "QScrollBar::handle:vertical {background:#cbb79c; border-radius:4px; min-height:28px;} "
                                "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {height:0;}")
        layout.addWidget(self.info)
        splitter.addWidget(right)
        splitter.setSizes([260, 1000, 340])
        splitter.setStretchFactor(1, 1)
        self.setStyleSheet("QMainWindow, QWidget {background:#f6f1e9;color:#302c28;} "
                           "QListWidget,QTextBrowser {background:#fffdf9;} "
                           "QListWidget::item {padding:8px;} QListWidget::item:selected {background:#d5e6ed;color:#172c38;}")
        self.items.currentItemChanged.connect(self.select)
        self.filter.currentIndexChanged.connect(self.populate)
        self.mode.currentIndexChanged.connect(self.render)
        QApplication.instance().installEventFilter(self)
        self.populate()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self.view.fit)

    def populate(self):
        previous = self.current
        self.items.clear()
        for pid in sorted(self.records):
            e = self.evaluations.get(pid)
            kind = self.filter.currentIndex()
            if ((kind == 1 and (not e or not (e["fp"] or e["fn"])))
                    or (kind == 2 and (not e or e["fp"] or e["fn"]))
                    or (kind == 3 and e)):
                continue
            text = f"{pid}\nTP {e['tp']} · FP {e['fp']} · FN {e['fn']}" if e else f"{pid}\n평가 제외"
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, pid)
            self.items.addItem(item)
            if pid == previous:
                self.items.setCurrentItem(item)
        if self.items.currentRow() < 0 and self.items.count():
            self.items.setCurrentRow(0)
        self.position.setText(f"{self.items.currentRow()+1} / {self.items.count()}")
        if not self.items.count():
            self.current = None
            self.view.scene().clear()
            self.info.setPlainText("조건에 맞는 이미지가 없습니다")
            self.position.setText("0 / 0")
            self.caption.clear()

    def eventFilter(self, obj, event):
        if self.isActiveWindow() and event.type() == QEvent.KeyPress and event.modifiers() == Qt.NoModifier:
            if event.key() in (Qt.Key_W, Qt.Key_S):
                step = -1 if event.key() == Qt.Key_W else 1
                row = self.items.currentRow() + step
                if 0 <= row < self.items.count():
                    self.items.setCurrentRow(row)
                return True
            if event.key() in (Qt.Key_A, Qt.Key_D):
                step = -1 if event.key() == Qt.Key_A else 1
                self.mode.setCurrentIndex((self.mode.currentIndex() + step) % self.mode.count())
                return True
        return super().eventFilter(obj, event)

    def select(self, item, previous=None):
        self.current = item.data(Qt.UserRole) if item else None
        self.position.setText(f"{self.items.currentRow()+1} / {self.items.count()}")
        self.render()

    def render(self, *_):
        self.view.scene().clear()
        self.caption.clear()
        if self.current is None:
            return
        pid = self.current
        e = self.evaluations.get(pid)
        def section(title, body):
            return (f'<h3 style="background:#eee2d1; color:#705438; padding:8px; '
                    f'font-size:12pt; font-weight:600;">{title}</h3>'
                    f'<p style="color:#514537; line-height:145%;">{body}</p>')

        details = section("이미지", f"<b>{escape(pid)}</b>")
        try:
            candidates_path = self.root / pid / "candidates.json"
            candidates = json.loads(candidates_path.read_text(encoding="utf-8-sig"))["candidates"] if candidates_path.exists() else []
            truth_labels = read_labels(portable_path(e["gt_path"])) if e else []
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.info.setHtml(details)
            self.caption.setText(f"후보·정답을 읽을 수 없습니다: {exc}")
            return
        classified = [c for c in candidates if c.get("class_name")]
        matched_classes = {m["candidate_index"]: truth_labels[m["gt_index"]][4]
                           for m in e["matches"]} if e else {}
        prediction_lines = []
        for candidate in classified:
            name = candidate["class_name"]
            line = (f"C{candidate['index']} · {escape(name)} "
                    f"({escape(CLASS_NAMES_KO.get(name, '미분류'))}) · {candidate['bbox']}")
            actual = matched_classes.get(candidate["index"])
            if actual is not None and name != CLASS_NAMES[actual]:
                actual_name = CLASS_NAMES[actual]
                line = (f'<span style="color:#b32e2e; font-weight:bold;">{line}'
                        f' · 정답 {escape(actual_name)} ({escape(CLASS_NAMES_KO[actual_name])})</span>')
            prediction_lines.append(line)
        predictions = section("후보별 예측 종류", "<br>".join(prediction_lines)) if classified else ""
        if e:
            details += section("검출 개수", f"정답 {e['gt_count']} / 후보 {e['candidate_count']}<br>"
                               f"<b style='color:#207536;'>TP {e['tp']}</b> &nbsp; "
                               f"<b style='color:#997000;'>FP {e['fp']}</b> &nbsp; "
                               f"<b style='color:#b32e2e;'>FN {e['fn']}</b>")
            details += section("평가 지표", f"정밀도 <b>{percent(e['precision'])}</b><br>"
                               f"재현율 <b>{percent(e['recall'])}</b><br>F1 <b>{percent(e['f1'])}</b>")
            if "classification" in e:
                classified = e["classification"]
                details += section("종류 포함 평가", f"정밀도 <b>{percent(classified['precision'])}</b><br>"
                                   f"재현율 <b>{percent(classified['recall'])}</b><br>F1 <b>{percent(classified['f1'])}</b>")
            details += predictions
            observations = []
            if e["fp"]:
                observations.append(f"오탐 {e['fp']}개: 정합 잔차·잡음·중복·박스 크기 확인")
            if e["fn"]:
                observations.append(f"미검출 {e['fn']}개: 누락 영역·박스 크기·위치 오차 확인")
            details += section("확인할 항목 · 원인 확정 아님", "<br>".join(observations) or "FP / FN = 0")
            details += section("매칭된 후보 ↔ 정답 · IoU", "<br>".join(
                f"C{m['candidate_index']} &#8596; G{m['gt_index']} &nbsp; <b>{m['iou']:.3f}</b>"
                for m in e["matches"]) or "매칭 없음")
        else:
            details += predictions
            details += section("평가 제외", escape(self.excluded.get(pid, {}).get("reason", "평가 기록 없음")))
        self.info.setHtml(details)
        try:
            record = self.records[pid]
            diagnosis_path = portable_path(record["diagnosis_path"])
            diagnosis = json.loads(diagnosis_path.read_text(encoding="utf-8-sig"))
            template = read_gray(portable_path(diagnosis["reference_path"]))
            image_path = record.get("inspection_image_path")
            aligned = read_gray(portable_path(image_path) if image_path else diagnosis_path.parent / "aligned.png")
            coverage = diagnosis.get("inlier_coverage")
            details += section("정합 상태", escape(str(diagnosis.get("alignment_status", diagnosis.get("status"))))
                               + f"<br>내점: {diagnosis.get('inliers')}<br>분포 면적: {percent(coverage)}"
                               + f"<br>강제 OK: {diagnosis.get('white_forced_ok', False)}"
                               + ("<br>검출 입력: 원본 test (흰색 강제 OK)"
                                  if record.get("inspection_source") == "original_test_white" else "<br>검출 입력: 정합 영상"))
            self.info.setHtml(details)
            mode = self.mode.currentIndex()
            if mode == 1:
                if template.shape != aligned.shape:
                    raise ValueError("Overlay image shapes differ")
                self.view.display(cv2.addWeighted(template, .5, aligned, .5, 0))
                self.caption.setText(f"{pid} · 템플릿 50% + 정합 검사 50% · 배선 경계가 겹치는지 확인")
            elif mode in (2, 3):
                filename = "diff.png" if mode == 2 else "mask.png"
                self.view.display(read_gray(self.root / pid / filename))
                self.caption.setText(f"{pid} | {filename}")
            else:
                truth = [label[:4] for label in truth_labels]
                self.view.display(comparison_images(template, aligned, candidates, truth, e["matches"] if e else []))
                self.caption.setText(f"{pid} · 왼쪽 템플릿 / 오른쪽 정합 검사 · BBox는 템플릿 좌표")
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
            self.caption.setText(f"표시할 수 없습니다: {exc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="확인할 결함 추출 실행 폴더")
    parser.add_argument("--split", choices=["all", "trainval", "test"], default="all")
    args = parser.parse_args()
    if args.root is None:
        suffix = "" if args.split == "all" else f"_{args.split}"
        try:
            args.root = latest_run(ROOT / f"outputs/akaze_inspection/defects{suffix}")
        except OSError as exc:
            parser.error(str(exc))
    app = QApplication(sys.argv[:1])
    configure_font(app)
    try:
        window = DefectReviewWindow(args.root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        QMessageBox.critical(None, "결과 읽기 실패", str(exc))
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
