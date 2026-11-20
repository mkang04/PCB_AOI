"""자동 정상·실패·리뷰 검토 및 수동 회전·이동 정합 GUI

실행: python tools/3-2-1_akaze_review_ui.py
python tools/3-2-1_akaze_review_ui.py --split test
기본은 최신 완료 실행이며, --results로 특정 실행 폴더를 지정할 수 있다.
휠=확대/축소, 드래그=이동. 판단과 메모는 선택 변경 시 자동 저장한다.
원본 진단은 수정하지 않고 결과 폴더의 manual_reviews.csv에 저장한다.
자동 정상도 목록에 표시하고 기본 수동 판정은 정상으로 기록한다(review_origin=auto_ok_default).
'수동 정합 화면'에서 3-2-2 편집기로 전환하며, 보정 H는 이미지별 manual_alignment.json에 저장한다.
"""

import argparse
import importlib
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QEvent
from PySide6.QtGui import QImage, QPixmap, QPainter, QFont, QFontDatabase, QColor
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QPushButton, QComboBox, QLineEdit, QListWidget, QListWidgetItem, QSplitter,
    QGraphicsView, QGraphicsScene, QSlider, QTextEdit, QFileDialog, QMessageBox, QStackedWidget, QAbstractSpinBox)

from run_paths import latest_run

registration = importlib.import_module("3-2_akaze_registration")
manual_alignment = importlib.import_module("3-2-2_manual_alignment")
PROJECT_ROOT, imread_gray = registration.PROJECT_ROOT, registration.imread_gray


REASONS = {
    "descriptor_missing": "특징점 기술자 부족", "insufficient_matches": "대응점 4쌍 미만",
    "insufficient_inliers": "내점 4개 미만", "low_inlier_count": "내점 10개 미만",
    "low_inlier_coverage": "내점 분포 면적 10% 미만", "implausible_geometry": "비정상 기하",
    "transform_not_estimated": "변환 추정 불가", "inlier_mask_missing": "내점 판정 없음",
    "invalid_transform": "유효하지 않은 변환", "opencv_error": "OpenCV 오류", "input_error": "입력 오류"}
JUDGMENTS = ["미검토", "정합 양호", "정합 불량", "판단 어려움"]
JUDGMENT_LABELS = {"미검토": "미검토", "정합 양호": "수동 정합 정상", "정합 불량": "수동 정합 불량", "판단 어려움": "판단 어려움"}
STATUS_NAMES = {"failed": "실패", "review": "리뷰 필요", "ok": "성공"}
STATUS_COLORS = {"failed": "#972e2b", "review": "#81430d", "ok": "#28734b"}
STATUS_BACKGROUNDS = {"failed": "#f9e9e7", "review": "#fff0dc", "ok": "#e5f2e9"}
STATUS_BORDERS = {"failed": "#d7aaa5", "review": "#d9b485", "ok": "#9fbea9"}


def judgment_for(record, saved):
    return saved.get(record["key"], {}).get("judgment", "정합 양호" if record["status"] == "ok" else "미검토")


def write_reviews(root, saved):
    if not saved:
        return
    fields = list(dict.fromkeys(key for entry in saved.values() for key in entry))
    temporary = root / "manual_reviews.csv.tmp"
    with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(saved.values())
    temporary.replace(root / 'manual_reviews.csv')


def configure_font(app):
    # 오프스크린 환경에서도 한글을 표시하도록 Windows 글꼴을 등록한다.
    font = QFont(app.font())
    font.setPointSize(11)
    font_path = Path("C:/Windows/Fonts/malgun.ttf")
    if font_path.exists():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        families = QFontDatabase.applicationFontFamilies(font_id)
        if families:
            font.setFamily(families[0])
    app.setFont(font)


def reason_text(value):
    return " / ".join(REASONS.get(v, v) for v in (value or "").split("|") if v) or "—"


def portable_path(value):
    # 팀원 컴퓨터의 절대 경로도 프로젝트 내부 경로로 찾아본다.
    path = Path(value)
    if path.is_file():
        return path
    parts = value.replace("\\", "/").split("/")
    for anchor in ("dataset", "outputs"):
        if anchor in parts:
            candidate = PROJECT_ROOT.joinpath(*parts[parts.index(anchor):])
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"파일을 찾을 수 없습니다: {value}")


def side_by_side(left, right):
    canvas = np.full((max(left.shape[0], right.shape[0]), left.shape[1]+right.shape[1]), 255, np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    canvas[:right.shape[0], left.shape[1]:] = right
    return canvas


class ImageView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#f1e9dd"))

    def display(self, array):
        self.scene().clear()
        if array.ndim == 2:
            array = np.ascontiguousarray(array)
            image = QImage(array.data, array.shape[1], array.shape[0], array.strides[0], QImage.Format_Grayscale8).copy()
        else:
            array = np.ascontiguousarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))
            image = QImage(array.data, array.shape[1], array.shape[0], array.strides[0], QImage.Format_RGB888).copy()
        self.scene().addPixmap(QPixmap.fromImage(image))
        self.scene().setSceneRect(self.scene().itemsBoundingRect())
        self.fit()

    def fit(self):
        self.resetTransform()
        if self.scene().items():
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def zoom(self, factor):
        scale = self.transform().m11() * factor
        if .02 <= scale <= 40:
            self.scale(factor, factor)

    def wheelEvent(self, event):
        self.zoom(1.2 if event.angleDelta().y() > 0 else 1/1.2)
        event.accept()


class ReviewWindow(QMainWindow):
    def __init__(self, root):
        super().__init__()
        self.setWindowTitle("PCB 정합 검토 · AKAZE 유사변환")
        self.resize(1550, 900)
        self.root = None
        self.records = []
        self.saved = {}
        self.current = None
        self.dirty = False
        self.loading = False
        self.cache = {}
        center = QWidget()
        self.setCentralWidget(center)
        layout = QVBoxLayout(center)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        top = QHBoxLayout()
        layout.addLayout(top)
        open_button = QPushButton("결과 폴더 열기")
        open_button.clicked.connect(self.choose_root)
        top.addWidget(open_button)
        self.edit_toggle = QPushButton("수동 정합 화면")
        self.edit_toggle.setCheckable(True)
        self.edit_toggle.setEnabled(False)
        self.edit_toggle.toggled.connect(self.toggle_editor)
        self.heading = QLabel()
        self.heading.setStyleSheet("font-weight: bold;")
        top.addWidget(self.heading, 1)
        for status in ("failed", "review", "ok"):
            badge = QLabel(STATUS_NAMES[status])
            badge.setStyleSheet(f"color: {STATUS_COLORS[status]}; background: {STATUS_BACKGROUNDS[status]}; padding: 6px 10px; border: 1px solid {STATUS_BORDERS[status]}; border-radius: 5px;")
            top.addWidget(badge)
        top.addWidget(self.edit_toggle)
        self.edit_toggle.setToolTip("검토 모드: F로 수동 정합 진입 · 수동 모드: F로 H 저장")
        split = QSplitter()
        layout.addWidget(split, 1)
        left = QWidget()
        left.setObjectName("reviewListPanel")
        ll = QVBoxLayout(left)
        self.status_filter = QComboBox()
        for name, value in [("전체 상태", ""), ("자동 정상", "ok"), ("리뷰 필요", "review"), ("실패", "failed")]:
            self.status_filter.addItem(name, value)
        self.reason_filter = QComboBox()
        self.search = QLineEdit()
        self.search.setPlaceholderText("이미지 ID 검색")
        self.judgment_filter = QComboBox()
        self.judgment_filter.addItem("모든 검토 상태", "")
        for judgment in JUDGMENTS:
            self.judgment_filter.addItem(JUDGMENT_LABELS[judgment], judgment)
        for widget in (self.status_filter, self.reason_filter, self.judgment_filter, self.search):
            ll.addWidget(widget)
        self.items = QListWidget()
        ll.addWidget(self.items, 1)
        self.count_label = QLabel()
        ll.addWidget(self.count_label)
        split.addWidget(left)
        middle = QWidget()
        ml = QVBoxLayout(middle)
        self.mode = QComboBox()
        self.mode.addItems(["나란히", "특징점", "선연결", "오버레이"])
        ml.addWidget(self.mode)
        self.caption = QLabel("이미지를 선택하세요")
        self.caption.setWordWrap(True)
        ml.addWidget(self.caption)
        self.view = ImageView()
        ml.addWidget(self.view, 1)
        self.blend = QSlider(Qt.Horizontal)
        self.blend.setRange(0, 100)
        self.blend.setValue(50)
        self.blend.setToolTip("검사 이미지 혼합 비율 (0=템플릿, 100=정합 검사)")
        ml.addWidget(self.blend)
        nav = QHBoxLayout()
        ml.addLayout(nav)
        for title, action in [("◀ 이전", lambda: self.navigate(-1)), ("다음 ▶", lambda: self.navigate(1)),
                              ("화면 맞춤", self.view.fit), ("원래 크기", self.view.resetTransform),
                              ("확대 +", lambda: self.view.zoom(1.2)), ("축소 -", lambda: self.view.zoom(1/1.2))]:
            button = QPushButton(title)
            button.clicked.connect(action)
            nav.addWidget(button)
        self.stack = QStackedWidget()
        self.stack.addWidget(middle)
        self.editor = manual_alignment.ManualAlignment(ImageView)
        self.editor.saved.connect(self.manual_saved)
        self.stack.addWidget(self.editor)
        self.stack.currentChanged.connect(lambda index: self.edit_toggle.setText("검토 모드로 돌아가기" if index else "수동 정합 화면"))
        split.addWidget(self.stack)
        right = QWidget()
        right.setObjectName("reviewDetailsPanel")
        rl = QVBoxLayout(right)
        self.status_badge = QLabel()
        rl.addWidget(self.status_badge)
        self.reason = QLabel()
        self.reason.setObjectName("decisionReason")
        self.reason.setTextFormat(Qt.PlainText)
        self.reason.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.reason.setWordWrap(True)
        self.reason.hide()
        rl.addWidget(self.reason)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        rl.addWidget(self.info)
        rl.addWidget(QLabel("사람의 검토 판단 (코드 판정은 유지)"))
        self.judgment = QComboBox()
        for judgment in JUDGMENTS:
            self.judgment.addItem(JUDGMENT_LABELS[judgment], judgment)
        for index, color in [(0, "#655449"), (1, STATUS_COLORS["ok"]),
                              (2, STATUS_COLORS["failed"]), (3, STATUS_COLORS["review"])]:
            self.judgment.setItemData(index, QColor(color), Qt.ForegroundRole)
        self.manual_badge = QLabel()
        rl.addWidget(self.judgment)
        rl.addWidget(self.manual_badge)
        rl.addWidget(QLabel("검토 메모"))
        self.notes = QTextEdit()
        rl.addWidget(self.notes, 1)
        save = QPushButton("판단·메모 저장")
        save.setObjectName("saveReview")
        save.clicked.connect(lambda: self.save_current())
        rl.addWidget(save)
        help_label = QLabel("검토 모드\nD/A: 표시 모드 · S/W: 다음/이전\nQ: 정상 · E: 불량 · F: 수동 정합\n\n수동 정합 모드\nA/D: 좌/우 1px · W/S: 위/아래 1px\nQ/E: 반시계/시계 0.1° · F: H 저장\n검토 복귀: 오른쪽 위 버튼\n\n판단 어려움은 선택 상자에서 지정합니다.\n휠: 확대/축소 · 드래그: 화면 이동\n텍스트·숫자 입력 중 단축키는 중지됩니다.")
        help_label.setWordWrap(True)
        help_label.setStyleSheet("color: #655449; font-size: 10pt;")
        rl.addWidget(help_label)
        split.addWidget(right)
        for panel_layout in (ll, ml, rl):
            panel_layout.setContentsMargins(8, 8, 8, 8)
            panel_layout.setSpacing(8)
        left.setMinimumWidth(220)
        right.setMinimumWidth(285)
        left.setMaximumWidth(310)
        right.setMaximumWidth(340)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([245, 1000, 310])
        self.splitter = split
        self.status_filter.currentIndexChanged.connect(self.filter_items)
        self.reason_filter.currentIndexChanged.connect(self.filter_items)
        self.judgment_filter.currentIndexChanged.connect(self.filter_items)
        self.search.textChanged.connect(self.filter_items)
        self.items.currentItemChanged.connect(self.select_item)
        self.mode.currentIndexChanged.connect(self.render)
        self.blend.valueChanged.connect(self.render)
        self.notes.textChanged.connect(self.mark_dirty)
        self.judgment.currentIndexChanged.connect(self.mark_dirty)
        QApplication.instance().installEventFilter(self)
        self.setStyleSheet("""
            QMainWindow, QWidget {background: #f8f3eb; color: #332920;}
            QWidget#reviewListPanel, QWidget#reviewDetailsPanel {background: #e8d8c2; border-radius: 7px;}
            QWidget#reviewListPanel QLabel, QWidget#reviewDetailsPanel QLabel {background: transparent;}
            QPushButton, QLineEdit, QComboBox {padding: 7px 9px; border: 1px solid #b9aa97; border-radius: 5px; background: #fffcf7;}
            QPushButton:hover {background: #f0e4d4;}
            QPushButton#saveReview {background: #795535;color: #fffaf2;font-weight: bold;}
            QWidget#reviewDetailsPanel QLabel#decisionReason {background: #fff3df;color: #4a3525;border: 1px solid #ffffff;border-radius: 5px;padding: 8px 9px;font-weight: bold;}
            QPushButton#saveReview:hover {background: #69482e;}
            QPushButton#saveReview:focus {border: 2px solid #332920;}
            QPushButton:pressed {background: #e8d7c0;}
            QLineEdit:focus, QTextEdit:focus, QComboBox:focus {border: 1px solid #795535;}
            QListWidget, QTextEdit {background: #fffcf7; border: 1px solid #b9aa97; border-radius: 5px; padding: 4px;}
            QListWidget::item {padding: 9px 7px; border-bottom: 1px solid #e9ded0;}
            QListWidget::item:selected {color: #332920; background: #ecdbc3; border: 1px solid #795535;}
            QSplitter::handle {background: #dfd1be;}
            QGraphicsView {border: 1px solid #b9aa97;}
            QSlider::groove:horizontal {height: 4px; background: #b9aa97;}
            QSlider::handle:horizontal {width: 14px; margin: -5px 0; background: #795535; border-radius: 7px;}
        """)
        if root.is_dir():
            self.load_root(root)
        else:
            self.heading.setText("결과 폴더를 열어주세요")

    def eventFilter(self, watched, event):
        # 메모·검색 입력과 대화상자의 키 입력은 그대로 유지한다.
        if (event.type() == QEvent.KeyPress and self.isActiveWindow()
                and QApplication.activeModalWidget() is None
                and event.modifiers() == Qt.NoModifier
                and event.key() in (Qt.Key_D, Qt.Key_A, Qt.Key_S, Qt.Key_W,
                                    Qt.Key_Q, Qt.Key_E, Qt.Key_F)):
            focus = QApplication.focusWidget()
            if not isinstance(focus, (QLineEdit, QTextEdit, QAbstractSpinBox)):
                key = event.key()
                if self.stack.currentIndex() == 1:
                    if self.current:
                        if key == Qt.Key_F:
                            if not event.isAutoRepeat():
                                self.editor.save()
                        else:
                            spin, step = {
                                Qt.Key_A: (self.editor.spins[0], -1), Qt.Key_D: (self.editor.spins[0], 1),
                                Qt.Key_W: (self.editor.spins[1], -1), Qt.Key_S: (self.editor.spins[1], 1),
                                Qt.Key_Q: (self.editor.angle, .1), Qt.Key_E: (self.editor.angle, -.1),
                            }[key]
                            spin.setValue(round(spin.value() + step, 1))
                elif not event.isAutoRepeat():
                    if key == Qt.Key_F:
                        if self.current:
                            self.edit_toggle.setChecked(True)
                    elif key in (Qt.Key_Q, Qt.Key_E):
                        if self.current:
                            self.judgment.setCurrentIndex({Qt.Key_Q: 1, Qt.Key_E: 2}[key])
                            self.save_current()
                    elif event.key() in (Qt.Key_D, Qt.Key_A):
                        self.cycle_mode(1 if event.key() == Qt.Key_D else -1)
                    else:
                        self.navigate(1 if event.key() == Qt.Key_S else -1)
                return True
        return super().eventFilter(watched, event)

    def cycle_mode(self, direction=1):
        # 변환이 없어 비활성화된 오버레이는 건너뛴다.
        for step in range(1, self.mode.count() + 1):
            index = (self.mode.currentIndex() + direction * step) % self.mode.count()
            if self.mode.model().item(index).isEnabled():
                self.mode.setCurrentIndex(index)
                return

    def mark_dirty(self):
        self.update_manual_badge()
        if not self.loading and self.current:
            self.dirty = True
            self.statusBar().showMessage("저장하지 않은 변경 사항이 있습니다")

    def update_manual_badge(self):
        text = self.judgment.currentData()
        status = {"정합 양호": "ok", "정합 불량": "failed", "판단 어려움": "review"}.get(text)
        self.manual_badge.setText(JUDGMENT_LABELS.get(text, text or "미검토"))
        self.manual_badge.setStyleSheet(f"padding: 6px; border-radius: 5px; color: {STATUS_COLORS.get(status, '#655449')}; background: {STATUS_BACKGROUNDS.get(status, '#eee5d9')};")

    def choose_root(self):
        folder = QFileDialog.getExistingDirectory(self, "진단 결과 폴더", str(self.root or PROJECT_ROOT / "outputs"))
        if folder:
            self.load_root(Path(folder))

    def load_root(self, root):
        if not self.save_current():
            return
        try:
            records = []
            # 최신 분리 폴더 및 초기 실패 전용 폴더 모두 지원한다.
            for p in sorted(root.rglob("diagnosis.json")):
                data = json.loads(p.read_text(encoding="utf-8"))
                if data.get("status") in ("ok", "review", "failed"):
                    data["folder"] = p.parent
                    data["key"] = data["status"] + ":" + data["id"]
                    records.append(data)
            if not records:
                raise ValueError("정합 diagnosis.json이 없는 폴더입니다")
            saved = {}
            if (root / "manual_reviews.csv").exists():
                with (root / "manual_reviews.csv").open(encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        saved[row["status"] + ":" + row["id"]] = row
            for record in records:
                if record["status"] == "ok" and record["key"] not in saved:
                    saved[record["key"]] = dict(id=record["id"], status="ok", judgment="정합 양호",
                        notes="", updated_at="", diagnosis_path=str(record["folder"] / "diagnosis.json"),
                        review_origin="auto_ok_default")
            write_reviews(root, saved)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "불러오기 실패", str(exc))
            return
        self.current = None
        self.dirty = False
        self.root, self.records, self.saved = root, records, saved
        self.reason_filter.blockSignals(True)
        self.reason_filter.clear()
        self.reason_filter.addItem("모든 사유", "")
        reasons = sorted({reason for r in records for reason in (r.get("reason") or "").split("|") if reason})
        for reason in reasons:
            self.reason_filter.addItem(reason_text(reason), reason)
        self.reason_filter.blockSignals(False)
        self.filter_items()

    def filter_items(self, *_):
        if self.root is None or not self.save_current():
            return
        previous = self.current["key"] if self.current else None
        self.items.blockSignals(True)
        self.items.clear()
        target = 0
        for record in self.records:
            judgment = judgment_for(record, self.saved)
            if self.status_filter.currentData() and record["status"] != self.status_filter.currentData():
                continue
            if self.reason_filter.currentData() and self.reason_filter.currentData() not in (record.get("reason") or "").split("|"):
                continue
            if self.search.text().strip() not in record["id"]:
                continue
            if self.judgment_filter.currentIndex() and judgment != self.judgment_filter.currentData():
                continue
            item = QListWidgetItem(f"{record['id']}  · {STATUS_NAMES[record['status']]}\n{JUDGMENT_LABELS.get(judgment, judgment)}")
            item.setForeground(QColor(STATUS_COLORS[record['status']]))
            item.setData(Qt.UserRole, record)
            self.items.addItem(item)
            if record["key"] == previous:
                target = self.items.count()-1
        self.items.blockSignals(False)
        self.current = None
        self.count_label.setText(f"표시 {self.items.count()} / 전체 {len(self.records)}건")
        counts = {s: sum(r['status'] == s for r in self.records) for s in ('ok','review','failed')}
        self.heading.setText(f"자동 정상 {counts['ok']} · 리뷰 필요 {counts['review']} · 실패 {counts['failed']}")
        self.heading.setToolTip(str(self.root))
        if self.items.count():
            self.items.setCurrentRow(target)
        else:
            self.info.clear()
            self.reason.clear()
            self.reason.hide()
            self.status_badge.clear()
            self.manual_badge.clear()
            self.notes.clear()
            self.view.scene().clear()
            self.caption.setText("조건에 맞는 이미지가 없습니다")
            self.edit_toggle.setEnabled(False)
            self.editor.setEnabled(False)

    def select_item(self, item, previous):
        if not self.save_current():
            self.items.blockSignals(True)
            self.items.setCurrentItem(previous)
            self.items.blockSignals(False)
            return
        self.current = item.data(Qt.UserRole) if item else None
        self.cache = {}
        if not self.current:
            return
        r = self.current
        saved = self.saved.get(r["key"], {})
        self.loading = True
        self.judgment.setCurrentIndex(self.judgment.findData(judgment_for(r, self.saved)))
        self.notes.setPlainText(saved.get("notes", ""))
        self.loading = False
        self.dirty = False
        coverage = r.get("inlier_coverage")
        coverage_text = f"{coverage*100:.2f}%" if coverage is not None else "미계산"
        status = r['status']
        self.status_badge.setText("코드 판정: " + STATUS_NAMES[status])
        self.status_badge.setStyleSheet(f"padding: 8px; border-radius: 5px; color: {STATUS_COLORS[status]}; background: {STATUS_BACKGROUNDS[status]};")
        self.update_manual_badge()
        self.reason.setText(f"판정 사유: {reason_text(r.get('reason'))}")
        self.reason.show()
        self.info.setText(f"ID: {r['id']}\n\n"
            f"특징점 (검사/기준): {r.get('keypoints_warped', '—')} / {r.get('keypoints_reference', '—')}\n"
            f"정방향 매칭: {r.get('forward_ratio_matches', '—')}\n양방향 대응점: {r.get('matches', '—')}\n"
            f"내점: {r.get('inliers') if r.get('inliers') is not None else '미계산'}\n"
            f"분포 면적: {coverage_text}\n기하 검사: {r.get('geometry_ok', '미계산')}")
        if saved.get("review_origin") == "auto_ok_default":
            self.info.setText(self.info.text() + "\n\n자동 정상의 기본 수동 판정입니다. 직접 확인 후 불량으로 변경할 수 있습니다.")
        model_item = self.mode.model().item(self.mode.findText("오버레이"))
        has_transform = r.get("H") is not None or (r['folder'] / 'manual_alignment.json').exists()
        model_item.setEnabled(has_transform)
        if self.mode.currentText() == "오버레이" and not has_transform:
            self.mode.setCurrentIndex(0)
        self.render()
        self.edit_toggle.setEnabled(True)
        self.editor.setEnabled(True)
        if self.edit_toggle.isChecked():
            self.load_editor()

    def load_editor(self):
        try:
            r = self.current
            moving = imread_gray(portable_path(r['moving_path']))
            reference = imread_gray(portable_path(r['reference_path']))
            self.editor.load(r, moving, reference)
            self.stack.setCurrentIndex(1)
            return True
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
            QMessageBox.warning(self, "수동 정합 불러오기 실패", str(exc))
            self.editor.record = None
            self.editor.dirty = False
            self.edit_toggle.blockSignals(True)
            self.edit_toggle.setChecked(False)
            self.edit_toggle.blockSignals(False)
            self.stack.setCurrentIndex(0)
            return False

    def toggle_editor(self, enabled):
        if not self.save_current():
            self.edit_toggle.blockSignals(True)
            self.edit_toggle.setChecked(not enabled)
            self.edit_toggle.blockSignals(False)
            return
        if enabled and self.current:
            self.load_editor()
        else:
            self.stack.setCurrentIndex(0)
            self.cache = {}
            self.render()

    def manual_saved(self):
        self.cache = {}
        self.mode.model().item(self.mode.findText("오버레이")).setEnabled(True)
        self.render()

    def render(self, *_):
        if not self.current:
            return
        r = self.current
        mode = self.mode.currentText()
        self.blend.setEnabled(mode == "오버레이")
        try:
            if mode in ("선연결", "특징점"):
                filename = "matches.png" if mode == "선연결" else "keypoints.png"
                data = np.fromfile(str(r['folder'] / filename), dtype=np.uint8)
                array = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if array is None:
                    raise ValueError("이미지 디코딩 실패")
                caption = "왼쪽=검사 입력 · 오른쪽=템플릿 | " + (
                    "초록=내점 · 빨강=외점 · 노랑=미판정" if mode == "선연결" else "초록=검출된 특징점")
            else:
                if not self.cache:
                    moving = imread_gray(portable_path(r['moving_path']))
                    reference = imread_gray(portable_path(r['reference_path']))
                    aligned = None
                    manual_path = r['folder'] / 'manual_alignment.json'
                    matrix = r.get('H')
                    if manual_path.exists():
                        data = json.loads(manual_path.read_text(encoding='utf-8'))
                        if data['id'] != r['id'] or data['H_direction'] != 'warped_to_reference':
                            raise ValueError('수동 H의 ID 또는 변환 방향이 다릅니다')
                        matrix = data['H']
                    if matrix is not None:
                        aligned = cv2.warpPerspective(moving, np.asarray(matrix, dtype=float),
                            (reference.shape[1], reference.shape[0]), borderValue=255)
                        if not manual_path.exists() and r.get('local') and (r['folder'] / 'aligned.png').exists():
                            aligned = imread_gray(r['folder'] / 'aligned.png')
                    self.cache = dict(moving=moving, reference=reference, aligned=aligned)
                c = self.cache
                if mode == "나란히":
                    image = c['aligned'] if c['aligned'] is not None else c['moving']
                    array = side_by_side(c['reference'], image)
                    caption = "왼쪽=템플릿 · 오른쪽=" + ("정합 검사 (진단용)" if c['aligned'] is not None else "원본 검사 (변환 없음)")
                else:
                    if c['aligned'] is None:
                        raise ValueError("변환이 없어 오버레이를 만들 수 없습니다")
                    alpha = self.blend.value()/100
                    array = cv2.addWeighted(c['reference'], 1-alpha, c['aligned'], alpha, 0)
                    caption = f"{'수동 H' if (r['folder'] / 'manual_alignment.json').exists() else '자동 H'} 오버레이 · 검사 {self.blend.value()}% / 템플릿 {100-self.blend.value()}%"
            self.view.display(array)
            self.caption.setText(caption)
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            self.view.scene().clear()
            self.caption.setText(f"이 모드를 표시할 수 없습니다: {exc}")

    def save_current(self):
        if hasattr(self, 'editor') and not self.editor.finish_edit():
            return False
        if not self.current or not self.dirty:
            return True
        r = self.current
        entry = dict(id=r['id'], status=r['status'], judgment=self.judgment.currentData(),
                     notes=self.notes.toPlainText(), updated_at=datetime.now().astimezone().isoformat(),
                     diagnosis_path=str(r['folder'] / 'diagnosis.json'), review_origin="human")
        updated = dict(self.saved)
        updated[r['key']] = entry
        try:
            write_reviews(self.root, updated)
        except OSError as exc:
            QMessageBox.warning(self, "저장 실패", f"선택을 유지합니다. CSV가 엑셀에서 열려 있는지 확인하세요.\n{exc}")
            return False
        self.saved = updated
        self.dirty = False
        item = self.items.currentItem()
        if item and item.data(Qt.UserRole)['key'] == r['key']:
            item.setText(f"{r['id']}  · {STATUS_NAMES[r['status']]}\n{JUDGMENT_LABELS[entry['judgment']]}")
        self.statusBar().showMessage(f"저장됨: {self.root / 'manual_reviews.csv'}", 6000)
        return True

    def navigate(self, step):
        row = self.items.currentRow() + step
        if 0 <= row < self.items.count():
            self.items.setCurrentRow(row)

    def closeEvent(self, event):
        if self.save_current():
            event.accept()
        else:
            event.ignore()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, help='확인할 정합 실행 폴더')
    parser.add_argument('--split', choices=['all', 'trainval', 'test'], default='all')
    args = parser.parse_args()
    if args.results is None:
        suffix = '_test' if args.split == 'test' else ''
        try:
            args.results = latest_run(PROJECT_ROOT / f'outputs/akaze_inspection/registration{suffix}')
        except OSError as exc:
            parser.error(str(exc))
    app = QApplication(sys.argv[:1])
    configure_font(app)
    window = ReviewWindow(args.results)
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
