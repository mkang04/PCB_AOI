"""대시보드 메인 창: 배치와 상태 전환만 담당한다 (pcb-aoi-gui-design 1.4~1.7, 2.3)."""

import json
from pathlib import Path

from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QMainWindow, QPushButton, QStackedWidget, QWidget)

from . import data, theme
from .widgets.compare_view import CompareView
from .widgets.image_view import ImageView, render_result
from .widgets.log_panel import LogPanel
from .widgets.result_panel import ResultPanel, set_badge
from .worker import InspectWorker, LoadWorker

# 1.7 화면 상태: 배지 문구, 배지 색, [검사 시작], [중지], 진행 바(None=숨김)
STATES = {
    "idle": ("대기 중", "info", True, False, None),
    "running": ("검사 중…", "info", False, True, 0),
    "done": ("검사 완료", "ok", True, False, 100),
    "error": ("오류 발생", "failed", True, False, None),
}


class Content(QWidget):
    """기준 1920×1080 비율로 각 영역을 배치하는 16:9 내용 영역."""

    def __init__(self, header, toolbar, center, panel, log):
        super().__init__()
        self.setObjectName("Content")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.parts = (header, toolbar, center, panel, log)
        for part in self.parts:
            part.setParent(self)
        self.scaled_layouts = []

    def resizeEvent(self, event):
        header, toolbar, center, panel, log = self.parts
        width, height = self.width(), self.height()
        scale = width / theme.BASE_WIDTH
        gap = max(8, round(theme.GAP_PX * scale))
        header_h = round(height * theme.HEADER_RATIO)
        toolbar_h = round(height * theme.TOOLBAR_RATIO)
        log_h = round(height * theme.LOG_RATIO)
        middle_h = height - header_h - toolbar_h - log_h - 5 * gap
        inner_w = width - 2 * gap
        image_w = round((width - 3 * gap) * theme.IMAGE_AREA_RATIO)
        y = gap
        header.setGeometry(QRect(gap, y, inner_w, header_h))
        y += header_h + gap
        toolbar.setGeometry(QRect(gap, y, inner_w, toolbar_h))
        y += toolbar_h + gap
        center.setGeometry(QRect(gap, y, image_w, middle_h))
        panel.setGeometry(QRect(2 * gap + image_w, y, width - 3 * gap - image_w, middle_h))
        y += middle_h + gap
        log.setGeometry(QRect(gap, y, inner_w, log_h))
        for layout in self.scaled_layouts:
            layout.setSpacing(gap)


class AspectContainer(QWidget):
    """창 안에 들어가는 가장 큰 16:9 영역에 내용을 두고, 남는 곳은 bg 여백으로 둔다."""

    def __init__(self, content):
        super().__init__()
        self.setObjectName("Root")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.content = content
        content.setParent(self)

    def resizeEvent(self, event):
        width = min(self.width(), self.height() * theme.BASE_WIDTH // theme.BASE_HEIGHT)
        height = width * theme.BASE_HEIGHT // theme.BASE_WIDTH
        self.content.setGeometry((self.width() - width) // 2, (self.height() - height) // 2, width, height)


class MainWindow(QMainWindow):
    def __init__(self, data_root=data.DEFAULT_DATA_ROOT):
        super().__init__()
        self.setWindowTitle("PCB AOI 검사 대시보드")
        self.setMinimumSize(theme.MIN_WIDTH, theme.MIN_HEIGHT)
        self.root = Path(data_root)
        self.samples, self.reviews, self.result = [], {}, None
        self.worker, self.load_worker, self._old_workers = None, None, set()
        self.state = "idle"

        # 헤더: 제목 · 현재 상태 배지
        header = QFrame()
        header.setObjectName("Header")
        title = QLabel("PCB AOI 검사 대시보드")
        title.setObjectName("HeaderTitle")
        self.header_id = QLabel("")
        self.header_id.setObjectName("HeaderCaption")
        self.state_badge = QLabel("")
        self.state_badge.setObjectName("Badge")
        row = QHBoxLayout(header)
        row.setContentsMargins(20, 0, 20, 0)
        row.addWidget(title)
        row.addSpacing(24)
        row.addWidget(self.header_id)
        row.addStretch(1)
        row.addWidget(self.state_badge, 0, Qt.AlignVCenter)

        # 툴바: [폴더] 검사 이미지 [검사 시작] [중지] [저장] [정답 표시] | [검사 보기] [정합 비교]
        toolbar = QFrame()
        toolbar.setObjectName("Toolbar")
        self.folder_button = QPushButton("폴더")
        self.folder_label = QLabel("")
        self.folder_label.setObjectName("Caption")
        image_label = QLabel("검사 이미지")
        image_label.setObjectName("Body")
        self.combo = QComboBox()
        self.combo.setMinimumWidth(190)
        self.combo.setMaxVisibleItems(20)
        self.prev_button, self.next_button = QPushButton("◀"), QPushButton("▶")
        for button in (self.prev_button, self.next_button):
            button.setFixedWidth(40)
        self.start_button = QPushButton("검사 시작")
        self.start_button.setObjectName("Primary")
        self.stop_button = QPushButton("중지")
        self.save_button = QPushButton("저장")
        self.gt_check = QCheckBox("정답 표시")
        self.view_inspect = QPushButton("검사 보기")
        self.view_compare = QPushButton("정합 비교")
        views = QButtonGroup(self)
        for index, button in enumerate((self.view_inspect, self.view_compare)):
            button.setCheckable(True)
            views.addButton(button, index)
        self.view_inspect.setChecked(True)
        bar = QHBoxLayout(toolbar)
        bar.setContentsMargins(12, 0, 12, 0)
        bar.setSpacing(8)
        for widget in (self.folder_button, self.folder_label):
            bar.addWidget(widget)
        bar.addSpacing(16)
        for widget in (image_label, self.combo, self.prev_button, self.next_button):
            bar.addWidget(widget)
        bar.addSpacing(16)
        for widget in (self.start_button, self.stop_button, self.save_button):
            bar.addWidget(widget)
        bar.addSpacing(12)
        bar.addWidget(self.gt_check)
        bar.addStretch(1)
        bar.addWidget(self.view_inspect)
        bar.addWidget(self.view_compare)

        # 4분할: 입력 → 처리 → 결과 순서 (1.6)
        self.temp_view = ImageView("기준 (temp)")
        self.aligned_view = ImageView("정합 (aligned)")
        self.diff_view = ImageView("차영상 (diff)")
        self.result_view = ImageView("결과 (BBox)", draw_boxes=True)
        grid_page = QWidget()
        grid = QGridLayout(grid_page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(self.temp_view, 0, 0)
        grid.addWidget(self.aligned_view, 0, 1)
        grid.addWidget(self.diff_view, 1, 0)
        grid.addWidget(self.result_view, 1, 1)
        self.compare_view = CompareView()
        self.center = QStackedWidget()
        self.center.addWidget(grid_page)
        self.center.addWidget(self.compare_view)

        self.panel = ResultPanel()
        self.log = LogPanel()
        content = Content(header, toolbar, self.center, self.panel, self.log)
        content.scaled_layouts.append(grid)
        self.setCentralWidget(AspectContainer(content))

        self.folder_button.clicked.connect(self.choose_folder)
        self.combo.currentIndexChanged.connect(self.select_index)
        self.prev_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(1))
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.save_button.clicked.connect(self.save)
        self.gt_check.toggled.connect(self.refresh_overlay)
        views.idClicked.connect(self.center.setCurrentIndex)
        self.panel.candidate_selected.connect(self.highlight)
        self.result_view.canvas.candidate_clicked.connect(self.on_box_clicked)

        self.set_state("idle")
        self.load_root(self.root)

    # ---------- 상태 ----------
    def set_state(self, state):
        self.state = state
        text, color, start, stop, progress = STATES[state]
        set_badge(self.state_badge, text, color)
        self.start_button.setEnabled(start and bool(self.samples))
        self.stop_button.setEnabled(stop)
        for widget in (self.folder_button, self.combo, self.prev_button, self.next_button):
            widget.setEnabled(state != "running")
        self.save_button.setEnabled(state != "running" and self._can_save())
        self.log.set_progress(progress is not None, progress or 0)

    def _can_save(self):
        return bool(self.result and self.result.get("candidates") is not None and self.result.get("inspection") is not None)

    # ---------- 데이터 ----------
    def load_root(self, root):
        self.root = Path(root)
        self.folder_label.setText(str(self.root.relative_to(data.PROJECT_ROOT)) if self.root.is_relative_to(data.PROJECT_ROOT) else str(self.root))
        self.samples = data.list_samples(self.root)
        self.reviews = data.read_reviews(self.root)
        self.compare_view.show_compare(data.load_compare(self.root))
        self.combo.blockSignals(True)
        self.combo.clear()
        for sample in self.samples:
            self.combo.addItem(f"{sample.id} · {data.STATUS_TEXT.get(sample.status, sample.status)}")
        self.combo.blockSignals(False)
        if not self.samples:
            self.log.add("오류", f"정합 결과가 없습니다: {self.root / data.REGISTRATION_DIR}")
            self.set_state("error")
            return
        counts = {s: sum(x.status == s for x in self.samples) for s in data.STATUS_ORDER}
        self.log.add("로드", f"데이터 폴더 {self.root.name} · 검사 이미지 {len(self.samples)}장 "
                            f"(정합 양호 {counts['ok']} · 검토 {counts['review']} · 실패 {counts['failed']})")
        self.set_state("idle")
        self.combo.setCurrentIndex(0)
        self.select_index(0)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "데이터 폴더 선택", str(self.root))
        if folder:
            self.load_root(folder)

    def step(self, delta):
        if self.samples:
            self.combo.setCurrentIndex((self.combo.currentIndex() + delta) % len(self.samples))

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Left, Qt.Key_Right) and self.state != "running":
            self.step(-1 if event.key() == Qt.Key_Left else 1)
        else:
            super().keyPressEvent(event)

    def current_sample(self):
        index = self.combo.currentIndex()
        return self.samples[index] if 0 <= index < len(self.samples) else None

    def select_index(self, index):
        sample = self.current_sample()
        if sample is None or self.state == "running":
            return
        self.set_state("idle")
        self.panel.show_notice("")
        worker = LoadWorker(self.root, sample, self.reviews)
        worker.done.connect(self.on_loaded)
        worker.failed.connect(self.on_failed)
        self._keep(worker)
        self.load_worker = worker
        worker.start()

    def _keep(self, worker):
        # 끝나기 전에 다른 영상을 고른 워커도 끝날 때까지 참조를 유지한다.
        self._old_workers.add(worker)
        worker.finished.connect(lambda w=worker: self._old_workers.discard(w))

    # ---------- 결과 표시 ----------
    def on_loaded(self, result):
        sample = self.current_sample()
        if sample is None or result["id"] != sample.id or self.state == "running":
            return
        self.show_result(result)
        count = result.get("candidates")
        detail = f"후보 {len(count)}개" if count is not None else "결함 추출 대상 아님"
        self.log.add("로드", f"{result['id']} 저장 결과 불러옴 ({result['badge'][0]}, {detail})")

    def show_result(self, result):
        self.result = result
        self.header_id.setText(result["id"])
        self.temp_view.set_array(result.get("template"))
        self.aligned_view.set_array(result.get("aligned"), result.get("aligned_note"))
        self.diff_view.set_array(result.get("diff"))
        source = result.get("inspection_source")
        self.result_view.set_array(result.get("inspection"),
                                   "원본 test (흰 바탕)" if source == "original_test_white" else "")
        self.panel.show_result(result)
        self.refresh_overlay()
        self.set_state(self.state)

    def refresh_overlay(self, *_):
        if not self.result:
            return
        self.result_view.canvas.set_overlay(self.result.get("candidates") or [], self.result.get("gt") or [],
                                            self.result_view.canvas.selected, self.gt_check.isChecked())

    def highlight(self, index):
        self.result_view.canvas.set_overlay(selected=index)

    def on_box_clicked(self, index):
        self.panel.select(index)
        self.highlight(index)

    # ---------- 검사 ----------
    def start(self):
        sample = self.current_sample()
        if sample is None:
            return
        self.panel.show_notice("")
        self.set_state("running")
        self.log.add("로드", f"{sample.id} 검사 시작")
        self.worker = InspectWorker(self.root, sample, self.reviews)
        self.worker.log.connect(self.log.add)
        self.worker.progress.connect(lambda value: self.log.set_progress(True, value))
        self.worker.done.connect(self.on_inspected)
        self.worker.failed.connect(self.on_failed)
        self._keep(self.worker)
        self.worker.start()

    def stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            self.log.add("로드", "검사를 중지했습니다")
        self.set_state("idle")

    def on_inspected(self, result):
        if self.sender() is not self.worker or self.state != "running":
            return
        self.set_state("done")
        self.show_result(result)

    def on_failed(self, message, detail):
        if self.sender() is self.load_worker and self.state == "running":
            return
        self.log.add("오류", detail)
        self.panel.show_notice(message)
        self.set_state("error")

    # ---------- 저장 ----------
    def save(self):
        if not self._can_save():
            return
        result = self.result
        folder = data.OUTPUT_DIR / result["id"]
        folder.mkdir(parents=True, exist_ok=True)
        image = render_result(result["inspection"], result["candidates"], result.get("gt") or [],
                              self.gt_check.isChecked())
        image_path = folder / "result.png"
        image.save(str(image_path))
        summary = dict(id=result["id"], source=result.get("source"), registration=result["badge"][0],
                       candidate_count=len(result["candidates"]), evaluation=result.get("evaluation"),
                       candidates=[{k: v for k, v in c.items() if k != "contours"} for c in result["candidates"]])
        (folder / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        self.log.add("저장", f"{image_path.relative_to(data.PROJECT_ROOT)} 외 result.json 저장")

    def closeEvent(self, event):
        for worker in list(self._old_workers):
            worker.requestInterruption()
            worker.wait(3000)
        super().closeEvent(event)
