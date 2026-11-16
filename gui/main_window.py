"""대시보드 메인 창: 배치와 상태 전환만 담당한다 (pcb-aoi-gui-design 1.6~1.7, 2.0)."""

import html
import json
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QCompleter, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSizeGrip,
                               QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)

from . import data, theme
from .widgets.compare_view import CompareView
from .widgets.image_view import FeatureLegend, FeatureLinks, ImageView, ZoomState, render_result
from .widgets.log_panel import LogPanel
from .widgets.result_panel import ResultPanel
from .widgets.window_frame import ShadowFrame
from .worker import IndexWorker, InspectWorker, KeypointWorker, LoadWorker

# 1.7 화면 상태: 배지 문구, 배지 색, [검사 시작], [중지], 진행 바(None=숨김)
STATES = {
    "idle": ("대기 중", "info", True, False, None),
    "running": ("검사 중…", "info", False, True, 0),
    "done": ("검사 완료", "ok", True, False, 100),
    "error": ("오류 발생", "failed", True, False, None),
}


def _vrule():
    line = QFrame()
    line.setObjectName("VRule")
    line.setFixedSize(1, 24)
    return line


class MainWindow(QMainWindow):
    def __init__(self, data_root=data.DEFAULT_DATA_ROOT):
        super().__init__()
        # 윈도우 기본 제목줄을 없애고, 창 이동·최소화·최대화·닫기는 상단 바가 맡는다.
        # 작업 표시줄에는 프로그램 이름이 보이도록 제목은 남겨 둔다.
        self.setWindowTitle("PCB AOI")
        self.setWindowFlag(Qt.FramelessWindowHint, True)
        # 창 둘레 그림자를 그리려고 창 배경을 투명하게 둔다(내용은 Root가 칠한다).
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        shadow = 2 * theme.WINDOW_SHADOW_MARGIN
        self.setMinimumSize(theme.MIN_WIDTH + shadow, theme.MIN_HEIGHT + shadow)
        self.root = Path(data_root)
        self.samples, self.visible, self.reviews, self.summary, self.result = [], [], {}, {}, None
        self.worker, self.load_worker, self.index_worker, self._old_workers = None, None, None, set()
        self.keypoint_worker = None
        self.state = "idle"
        self.zoom = ZoomState()

        # ---------- 상단 바: 로고 · 영상 탐색 | 보기 전환 · 정답 · 저장 · 검사 · 상태 ----------
        top = QFrame()
        top.setObjectName("TopBar")
        top.setFixedHeight(theme.TOPBAR_HEIGHT)
        logo = QFrame()
        logo.setObjectName("LogoMark")
        logo.setFixedSize(16, 16)
        title = QLabel("PCB AOI")
        title.setObjectName("AppTitle")
        self.filter_combo = QComboBox()
        for name, _ in data.FILTERS:
            self.filter_combo.addItem(name)
        self.filter_combo.setToolTip("영상 목록 필터 (오검출·미검출은 집계가 끝나면 선택 가능)")
        self.filter_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.filter_combo.setMinimumContentsLength(12)
        self.combo = QComboBox()
        # 좁은 창(1280)에서도 버튼과 겹치지 않도록 글자 수 기준으로 줄어들게 한다.
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(20)
        self.combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo.setMaximumWidth(380)
        # ID를 직접 입력해 찾을 수 있게 한다(입력 중 목록에서 포함 검색).
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.NoInsert)
        self.combo.completer().setFilterMode(Qt.MatchContains)
        self.combo.completer().setCompletionMode(QCompleter.PopupCompletion)
        self.combo.lineEdit().setPlaceholderText("ID 입력 후 Enter")
        self.combo.setToolTip("영상 선택. ID를 입력하고 Enter로 바로 이동")
        self.prev_button, self.next_button = QPushButton(), QPushButton()
        for button, icon, tip in ((self.prev_button, "chevron-left.svg", "이전 영상 (←)"),
                                  (self.next_button, "chevron-right.svg", "다음 영상 (→)")):
            button.setObjectName("Icon")
            button.setIcon(QIcon(str(theme.ASSETS / icon)))
            button.setIconSize(QSize(16, 16))
            button.setToolTip(tip)

        segmented = QFrame()
        segmented.setObjectName("Segmented")
        self.view_inspect = QPushButton("검사")
        self.view_compare = QPushButton("정합 비교")
        self.view_inspect.setToolTip("검사 결과 4분할 보기 (Ctrl+1)")
        self.view_compare.setToolTip("akaze_failure_compare.csv 정합 설정 비교 표 (Ctrl+2)")
        views = QButtonGroup(self)
        seg = QHBoxLayout(segmented)
        seg.setContentsMargins(3, 3, 3, 3)
        seg.setSpacing(2)
        for index, button in enumerate((self.view_inspect, self.view_compare)):
            button.setCheckable(True)
            views.addButton(button, index)
            seg.addWidget(button)
        self.view_inspect.setChecked(True)
        self.gt_check = QCheckBox("정답 표시")
        self.gt_check.setToolTip("정답(GT) BBox를 초록 점선으로 표시 (G). 미검출 정답은 항상 표시")
        # 정합 특징점: 기준·정합 칸에 매칭된 AKAZE 특징점을 찍고, 두 칸 사이를 선으로 잇는다.
        self.feature_check = QCheckBox("특징점")
        self.feature_check.setToolTip("기준·정합 칸에 정합 매칭 특징점 표시 (K). 청록 = 내점(정합에 쓰임), 주황 = 외점")
        self.link_check = QCheckBox("매칭 선")
        self.link_check.setToolTip("기준 칸과 정합 칸의 같은 특징점을 선으로 잇기 (M). 청록 = 내점, 주황 = 외점")
        self.save_button = QPushButton("저장")
        self.save_button.setIcon(QIcon(str(theme.ASSETS / "save.svg")))
        self.save_button.setToolTip("결과 영상과 JSON을 outputs/dashboard에 저장 (Ctrl+S)")
        # [검사 시작]과 [중지]는 한 버튼: 검사 중에는 같은 자리에서 [중지]가 된다.
        self.start_button = QPushButton("검사 시작")
        self.start_button.setObjectName("Primary")
        self.start_button.setMinimumWidth(96)
        self.state_dot = QLabel()
        self.state_dot.setObjectName("StateDot")
        self.state_dot.setFixedSize(8, 8)
        self.state_text = QLabel("")
        self.state_text.setObjectName("StateText")

        bar = QHBoxLayout(top)
        bar.setContentsMargins(20, 0, 16, 0)
        bar.setSpacing(8)
        bar.addWidget(logo)
        bar.addWidget(title)
        bar.addSpacing(12)
        bar.addWidget(_vrule())
        bar.addSpacing(12)
        bar.addWidget(self.filter_combo)
        bar.addWidget(self.combo, 1)
        bar.addWidget(self.prev_button)
        bar.addWidget(self.next_button)
        bar.addStretch(1)
        bar.addWidget(segmented, 0, Qt.AlignVCenter)
        bar.addSpacing(8)
        bar.addWidget(self.gt_check)
        bar.addSpacing(4)
        bar.addWidget(self.save_button)
        bar.addWidget(self.start_button)
        bar.addSpacing(8)
        bar.addWidget(self.state_dot)
        bar.addWidget(self.state_text)
        # 제목줄 대신 쓰는 창 버튼: 최소화 · 최대화/복원 · 닫기
        bar.addSpacing(12)
        bar.addWidget(_vrule())
        self.min_button, self.max_button, self.close_button = QPushButton(), QPushButton(), QPushButton()
        for button, icon, tip, name in ((self.min_button, "win-minimize.svg", "최소화", "WinButton"),
                                        (self.max_button, "win-maximize.svg", "최대화", "WinButton"),
                                        (self.close_button, "win-close.svg", "닫기", "WinClose")):
            button.setObjectName(name)
            button.setIcon(QIcon(str(theme.ASSETS / icon)))
            button.setIconSize(QSize(16, 16))
            button.setToolTip(tip)
            button.setFocusPolicy(Qt.NoFocus)
            bar.addWidget(button)
        self.min_button.clicked.connect(self.showMinimized)
        self.max_button.clicked.connect(self.toggle_maximized)
        self.close_button.clicked.connect(self.close)
        # 상단 바의 빈 곳을 끌면 창이 움직이고, 두 번 누르면 최대화·복원한다.
        self._drag_widgets = (top, logo, title)
        for widget in self._drag_widgets:
            widget.installEventFilter(self)

        # ---------- 이미지 작업대: 입력 → 처리 → 결과 순서 (1.6), 네 칸이 같은 확대 영역을 본다 ----------
        self.temp_view = ImageView("기준 (temp)", self.zoom)
        self.aligned_view = ImageView("정합 (aligned)", self.zoom)
        self.diff_view = ImageView("차영상 (diff)", self.zoom)
        self.result_view = ImageView("결과 (BBox)", self.zoom, draw_boxes=True)
        # [특징점]·[매칭 선]은 기준·정합 칸에만 해당하므로 정합 칸 제목 줄에 둔다(상단 바 폭 절약).
        self.aligned_view.add_control(self.feature_check)
        self.aligned_view.add_control(self.link_check)
        # 특징점 색 범례는 기준 칸 제목 줄에 둔다.
        self.feature_legend = FeatureLegend()
        self.feature_legend.setAccessibleName("특징점 범례: 청록 정합에 쓴 매칭, 주황 버린 매칭, 회색 매칭 안 됨")
        self.temp_view.add_control(self.feature_legend)
        workbench = QWidget()
        workbench.setObjectName("Workbench")
        workbench.setAttribute(Qt.WA_StyledBackground, True)
        grid = QGridLayout(workbench)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(theme.CELL_GAP)
        grid.addWidget(self.temp_view, 0, 0)
        grid.addWidget(self.aligned_view, 0, 1)
        grid.addWidget(self.diff_view, 1, 0)
        grid.addWidget(self.result_view, 1, 1)
        # 기준 칸 ↔ 정합 칸 매칭 선 (작업대 전체를 덮는 투명 덮개)
        self.feature_links = FeatureLinks(workbench, self.temp_view.canvas, self.aligned_view.canvas)
        self.compare_view = CompareView()
        compare_page = QWidget()
        compare_page.setObjectName("ComparePage")
        compare_page.setAttribute(Qt.WA_StyledBackground, True)
        page = QVBoxLayout(compare_page)
        page.setContentsMargins(24, 24, 24, 24)
        page.addWidget(self.compare_view)
        page.addStretch(1)
        self.center = QStackedWidget()
        self.center.addWidget(workbench)
        self.center.addWidget(compare_page)

        self.panel = ResultPanel()
        self.panel.setAttribute(Qt.WA_StyledBackground, True)
        self.log = LogPanel()
        # 데이터 폴더는 자주 바꾸지 않으므로 상태 줄에 둔다.
        self.folder_button = QPushButton("")
        self.folder_button.setObjectName("Link")
        self.folder_button.setIcon(QIcon(str(theme.ASSETS / "folder.svg")))
        self.folder_button.setToolTip("데이터 폴더 바꾸기 (akaze_inspection·DeepPCB·warped_persp0가 있는 폴더)")
        self.log.left.addWidget(self.folder_button)
        # 테두리가 없으므로 오른쪽 아래 모서리를 끌어 창 크기를 바꾼다.
        self.size_grip = QSizeGrip(self.log.bar)
        self.log.bar.layout().addWidget(self.size_grip, 0, Qt.AlignBottom | Qt.AlignRight)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.center, 1)
        body.addWidget(self.panel)
        root = QWidget()
        root.setObjectName("Root")
        root.setAttribute(Qt.WA_StyledBackground, True)
        column = QVBoxLayout(root)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(top)
        column.addLayout(body, 1)
        column.addWidget(self.log)
        # 내용(root) 둘레에 그림자 여백을 둔다. 여백을 끌면 창 크기가 바뀐다.
        self.frame = ShadowFrame(root)
        self.setCentralWidget(self.frame)
        # 로그는 배치에 넣지 않고 화면 위로 올라오는 바텀시트로 띄운다.
        self.log.attach_sheet(root)

        self.folder_button.clicked.connect(self.choose_folder)
        self.filter_combo.currentIndexChanged.connect(self.apply_filter)
        self.filter_combo.activated.connect(self._mark_filter_touched)
        self.combo.currentIndexChanged.connect(self.select_index)
        # 좁은 칸에서도 ID(글자 앞부분)가 보이도록 커서를 맨 앞에 둔다.
        self.combo.currentIndexChanged.connect(lambda *_: self.combo.lineEdit().setCursorPosition(0))
        self.combo.lineEdit().returnPressed.connect(self.find_id)
        self.prev_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(1))
        self.start_button.clicked.connect(lambda: self.stop() if self.state == "running" else self.start())
        self.save_button.clicked.connect(self.save)
        self.gt_check.toggled.connect(self.refresh_overlay)
        self.feature_check.toggled.connect(self.refresh_features)
        self.link_check.toggled.connect(self.refresh_features)
        self.zoom.changed.connect(self.feature_links.update)
        views.idClicked.connect(self.center.setCurrentIndex)
        self.panel.candidate_selected.connect(self.highlight)
        self.panel.open_folder.connect(lambda path: QDesktopServices.openUrl(QUrl.fromLocalFile(path)))
        self.result_view.canvas.candidate_clicked.connect(self.on_box_clicked)
        self.zoom.changed.connect(self.update_zoom_caption)

        # 키보드: 마우스로 누를 때는 포커스를 가져가지 않고(테두리가 남지 않게) Tab으로만 이동한다.
        for widget in (self.prev_button, self.next_button, self.view_inspect, self.view_compare, self.gt_check,
                       self.feature_check, self.link_check, self.save_button, self.start_button, self.folder_button, self.log.toggle):
            widget.setFocusPolicy(Qt.TabFocus)
        # 스크린 리더용 이름 (아이콘만 있는 버튼 포함)
        for widget, name in ((self.filter_combo, "영상 필터"), (self.combo, "검사 영상 선택"),
                             (self.prev_button, "이전 영상"), (self.next_button, "다음 영상"),
                             (self.save_button, "결과 저장"), (self.gt_check, "정답 표시"),
                             (self.feature_check, "특징점 표시"), (self.link_check, "특징점 매칭 선 표시"),
                             (self.view_inspect, "검사 보기"), (self.view_compare, "정합 비교 보기"),
                             (self.folder_button, "데이터 폴더 바꾸기"), (self.log.toggle, "로그 펼치기")):
            widget.setAccessibleName(name)
        # 탭 순서 = 화면 순서 (상단 바 왼쪽 → 오른쪽 → 후보 목록 → 상태 줄)
        order = [self.filter_combo, self.combo, self.prev_button, self.next_button, self.view_inspect,
                 self.view_compare, self.gt_check, self.feature_check, self.link_check, self.save_button, self.start_button, self.panel.table,
                 self.panel.fold, self.folder_button, self.log.toggle]
        for first, second in zip(order, order[1:]):
            QWidget.setTabOrder(first, second)

        # 단축키: ←/→ 영상 이동, Space 다음 의심 후보, F5 검사 시작, Ctrl+S 저장, G 정답 표시,
        # +/- 확대·축소, Shift+방향키 확대 영역 이동, Esc 전체 보기
        aspect = lambda: self.result_view.canvas.aspect()  # noqa: E731
        shortcuts = [(Qt.Key_Left, lambda: self.step(-1)), (Qt.Key_Right, lambda: self.step(1)),
                     (Qt.Key_Space, self.next_suspect), (Qt.Key_F5, self.start), (QKeySequence.Save, self.save),
                     (Qt.Key_G, self.gt_check.toggle), (Qt.Key_Escape, self.on_escape),
                     (Qt.Key_K, self.feature_check.toggle), (Qt.Key_M, self.link_check.toggle),
                     # 보기 전환 버튼 묶음은 Tab으로 선택된 쪽만 가므로 단축키로도 바꿀 수 있게 한다.
                     ("Ctrl+1", self.view_inspect.click), ("Ctrl+2", self.view_compare.click),
                     (Qt.Key_Plus, lambda: self.zoom.zoom_center(1.25, aspect())),
                     (Qt.Key_Equal, lambda: self.zoom.zoom_center(1.25, aspect())),
                     (Qt.Key_Minus, lambda: self.zoom.zoom_center(0.8, aspect())),
                     ("Shift+Left", lambda: self.zoom.pan_fraction(-.15, 0)),
                     ("Shift+Right", lambda: self.zoom.pan_fraction(.15, 0)),
                     ("Shift+Up", lambda: self.zoom.pan_fraction(0, -.15)),
                     ("Shift+Down", lambda: self.zoom.pan_fraction(0, .15))]
        for key, slot in shortcuts:
            QShortcut(QKeySequence(key), self, activated=slot)
        # 결과 패널 아래쪽 빈 곳에 쓸 수 있는 단축키를 늘 보여준다(위 목록과 같이 고친다).
        self.panel.set_shortcuts([
            (["←", "→"], "이전·다음 영상"), (["Space"], "다음 의심 후보"),
            (["F5"], "검사 시작"), (["Ctrl", "S"], "저장"),
            (["G"], "정답 표시"), (["K"], "특징점"),
            (["M"], "매칭 선"), (["Ctrl", "1/2"], "보기 전환"),
            (["+", "-"], "확대·축소 (휠)"), (["Shift", "←↑↓→"], "영역 이동"),
            (["Esc"], "전체 보기 · 로그 닫기"),
        ])
        self.selected_key, self._pending_suspect, self._filter_touched = None, False, False

        self.set_state("idle")
        self.load_root(self.root)

    def resizeEvent(self, event):
        # 오른쪽 패널 폭: 창 폭의 24% (340~460px)
        super().resizeEvent(event)
        width = int(min(max(self.width() * theme.PANEL_RATIO, theme.PANEL_MIN), theme.PANEL_MAX))
        self.panel.setFixedWidth(width)


    # ---------- 상태 ----------
    def set_state(self, state):
        self.state = state
        text, color, start, stop, progress = STATES[state]
        for label in (self.state_dot, self.state_text):
            label.setProperty("state", color)
            label.style().unpolish(label)
            label.style().polish(label)
        self.state_text.setText(text)
        blocked = self._blocked()
        running = state == "running"
        # 검사 중에는 같은 버튼이 [중지]가 된다.
        self.start_button.setText("중지" if running else "검사 시작")
        self.start_button.setAccessibleName("검사 중지" if running else "검사 시작")
        self.start_button.setProperty("running", running)
        self.start_button.style().unpolish(self.start_button)
        self.start_button.style().polish(self.start_button)
        self.start_button.setEnabled(stop if running else (start and self.current_sample() is not None and not blocked))
        self.start_button.setToolTip("검사 중지" if running else
                                     (blocked or "저장된 정합 결과로 결함 추출·분류를 다시 실행 (F5)"))
        for widget in (self.folder_button, self.filter_combo, self.combo, self.prev_button, self.next_button):
            widget.setEnabled(not running)
        self.save_button.setEnabled(not running and self._can_save())
        self.log.set_progress(progress is not None, progress or 0)

    def _blocked(self):
        # 정합이 승인되지 않은 영상은 검사할 수 없으므로 [검사 시작]을 끈다.
        sample = self.current_sample()
        if sample is None:
            return None
        if self.result and self.result["id"] == sample.id:
            return self.result.get("blocked")
        return self.summary.get(sample.id, {}).get("blocked")

    def _can_save(self):
        return bool(self.result and self.result.get("candidates") is not None and self.result.get("inspection") is not None)

    # ---------- 데이터 ----------
    def load_root(self, root):
        self.root = Path(root)
        name = self.root.relative_to(data.PROJECT_ROOT).as_posix() if self.root.is_relative_to(data.PROJECT_ROOT) else str(self.root)
        self.folder_button.setText(f"데이터: {name}")
        self.samples = data.list_samples(self.root)
        self.reviews = data.read_reviews(self.root)
        self.summary, self.result = {}, None
        self.compare_view.show_compare(data.load_compare(self.root))
        self._set_filter_enabled("suspect", False)
        if not self.samples:
            self.visible = []
            self.combo.clear()
            self.log.add("오류", f"정합 결과가 없습니다: {data.registration_dir(self.root)}")
            self.set_state("error")
            return
        counts = {s: sum(x.status == s for x in self.samples) for s in data.STATUS_ORDER}
        self.log.add("로드", f"데이터 폴더 {self.root.name} · 검사 이미지 {len(self.samples)}장 "
                            f"(정합 양호 {counts['ok']} · 검토 필요 {counts['review']} · 정합 실패 {counts['failed']})")
        # 어느 실행 결과를 읽는지 남긴다(3-2·3-3은 실행마다 날짜·시간 폴더를 새로 만든다).
        self.log.add("로드", f"정합 결과 {data.registration_dir(self.root).name} · "
                            f"결함 결과 {data.defects_dir(self.root).name}")
        self.apply_filter()
        # 필터용 집계는 백그라운드에서 한다.
        if self.index_worker and self.index_worker.isRunning():
            self.index_worker.requestInterruption()
        self.index_worker = IndexWorker(self.root, self.samples, self.reviews)
        self.index_worker.log.connect(self.log.add)
        self.index_worker.progress.connect(self.on_index_progress)
        self.index_worker.done.connect(self.on_indexed)
        self._keep(self.index_worker)
        self.index_worker.start()

    def _set_filter_enabled(self, key, enabled):
        index = [k for _, k in data.FILTERS].index(key)
        self.filter_combo.model().item(index).setEnabled(enabled)

    def _suspect_item(self):
        return self.filter_combo.model().item([k for _, k in data.FILTERS].index("suspect"))

    def on_index_progress(self, done, total):
        if self.sender() is self.index_worker:
            self._suspect_item().setText(f"오검출·미검출 있음 (집계 중 {done}/{total})")

    def _mark_filter_touched(self, *_):
        self._filter_touched = True

    def on_indexed(self, summary):
        if self.sender() is not self.index_worker:
            return
        self.summary = summary
        item = self._suspect_item()
        item.setText(data.FILTERS[item.row()][0])
        self._set_filter_enabled("suspect", True)
        if not self._filter_touched and self.filter_combo.currentIndex() == 0 and self.state != "running":
            # 검토자가 먼저 볼 영상(오검출·미검출 있음)으로 기본 필터를 바꾼다.
            self.filter_combo.setCurrentIndex(item.row())
            self.log.add("평가", "기본 필터를 '오검출·미검출 있음'으로 바꿨습니다 (Space: 다음 의심 후보)")
        else:
            self.apply_filter()

    def _matches(self, sample, key):
        if key is None:
            return True
        info = self.summary.get(sample.id)
        if key == "suspect":
            return bool(info and (info["fp"] or info["fn"]))
        state = info["badge"][1] if info else data.STATUS_STATE[sample.status]
        return state == key

    def _item_text(self, sample):
        info = self.summary.get(sample.id)
        if not info:
            return f"{sample.id} · {data.STATUS_TEXT.get(sample.status, sample.status)}"
        parts = [sample.id, info["badge"][0]]
        parts += [f"{name} {info[key]}" for key, name in (("fp", "오검출"), ("fn", "미검출")) if info[key]]
        return " · ".join(parts)

    def apply_filter(self, *_):
        key = data.FILTERS[self.filter_combo.currentIndex()][1]
        current = self.current_sample()
        self.visible = [s for s in self.samples if self._matches(s, key)]
        self.combo.blockSignals(True)
        self.combo.clear()
        for sample in self.visible:
            self.combo.addItem(self._item_text(sample))
        ids = [s.id for s in self.visible]
        keep = current is not None and current.id in ids
        self.combo.setCurrentIndex(ids.index(current.id) if keep else (0 if ids else -1))
        self.combo.blockSignals(False)
        if not ids:
            self.show_empty(f"'{self.filter_combo.currentText()}' 조건에 맞는 영상이 없습니다. "
                            "필터를 '전체'로 바꾸세요.")
            return
        if not (keep and self.result and self.result["id"] == current.id):
            self.select_index(self.combo.currentIndex())
        else:
            self.set_state(self.state)

    def show_empty(self, message):
        # 필터 결과가 없으면 이전 영상을 지우고 안내만 남긴다.
        self.result = None
        for canvas in self._canvases():
            canvas.set_loading(False)
        self.zoom.reset()
        for view in (self.temp_view, self.aligned_view, self.diff_view, self.result_view):
            view.set_array(None, empty_text="표시할 영상 없음")
        self.result_view.canvas.set_overlay([], [], None, missed=[])
        self.refresh_features()
        self.panel.clear(message)
        self.log.add("로드", message)
        self.update_zoom_caption()
        self.set_state("idle")

    def find_id(self):
        # 입력한 ID(일부도 가능)로 이동한다. 필터에 없으면 '전체'로 바꿔서 찾는다.
        text = self.combo.lineEdit().text().strip().split(" ")[0]
        if not text:
            return
        for pool, reset_filter in ((self.visible, False), (self.samples, True)):
            match = next((s for s in pool if s.id == text), None) or next((s for s in pool if text in s.id), None)
            if match:
                if reset_filter:
                    self._filter_touched = True
                    self.filter_combo.setCurrentIndex(0)
                self.combo.setCurrentIndex([s.id for s in self.visible].index(match.id))
                self.combo.lineEdit().setText(self.combo.currentText())
                return
        self.log.add("로드", f"ID '{text}'를 찾을 수 없습니다")
        self.combo.lineEdit().setText(self.combo.currentText())

    def _suspects(self, result):
        # 영상 안의 의심 항목 순서: 오검출 후보, 그다음 미검출 정답
        verdicts = result.get("verdicts") or {}
        keys = [c["index"] for c in result.get("candidates") or [] if verdicts.get(c["index"]) == "오검출"]
        return keys + [-(j + 1) for j in range(len(result.get("missed_rows") or []))]

    def next_suspect(self):
        # Space: 현재 영상의 다음 오검출·미검출로, 없으면 다음 의심 영상의 첫 항목으로 이동한다.
        if self.state == "running" or not self.result:
            return
        keys = self._suspects(self.result)
        if self.selected_key in keys:
            keys = keys[keys.index(self.selected_key) + 1:]
        if keys:
            self.panel.select(keys[0])
            self.highlight(keys[0])
            return
        ids = [s.id for s in self.visible]
        start = ids.index(self.result["id"]) if self.result["id"] in ids else -1
        for offset in range(1, len(ids) + 1):
            sample = self.visible[(start + offset) % len(ids)]
            info = self.summary.get(sample.id)
            if info and (info["fp"] or info["fn"]) and sample.id != self.result["id"]:
                self._pending_suspect = True
                self.combo.setCurrentIndex(ids.index(sample.id))
                return
        self.log.add("평가", "더 볼 오검출·미검출이 없습니다")

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "데이터 폴더 선택", str(self.root))
        if folder:
            self.load_root(folder)

    def step(self, delta):
        if self.visible and self.state != "running":
            self.combo.setCurrentIndex((self.combo.currentIndex() + delta) % len(self.visible))

    def current_sample(self):
        index = self.combo.currentIndex()
        return self.visible[index] if 0 <= index < len(self.visible) else None

    def select_index(self, index):
        sample = self.current_sample()
        if sample is None or self.state == "running":
            return
        self.set_state("idle")
        self.panel.show_notice("")
        self.panel.show_info("")
        self.panel.show_loading(sample.id)
        worker = LoadWorker(self.root, sample, self.reviews)
        worker.done.connect(self.on_loaded)
        worker.failed.connect(self.on_failed)
        self._keep(worker)
        self.load_worker = worker
        worker.start()
        # 150ms 안에 끝나지 않으면 네 칸을 흐리게 덮어 이전 영상이 남아 보이지 않게 한다.
        QTimer.singleShot(150, lambda sid=sample.id: self._show_loading(sid))

    def _canvases(self):
        return [v.canvas for v in (self.temp_view, self.aligned_view, self.diff_view, self.result_view)]

    def _show_loading(self, sample_id):
        sample = self.current_sample()
        waiting = self.load_worker is not None and self.load_worker.isRunning()
        if waiting and sample is not None and sample.id == sample_id and not (self.result and self.result["id"] == sample_id):
            for canvas in self._canvases():
                canvas.set_loading(True)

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
        if self._pending_suspect:
            # Space로 넘어온 영상이면 첫 의심 항목을 바로 확대한다.
            self._pending_suspect = False
            keys = self._suspects(result)
            if keys:
                self.panel.select(keys[0])
                self.highlight(keys[0])

    def show_result(self, result):
        new_image = not self.result or self.result["id"] != result["id"]
        if not new_image and self.result.get("keypoints") is not None:
            # 같은 영상을 검사해 결과가 바뀌어도 다시 찾은 특징점은 그대로 쓴다.
            result.setdefault("keypoints", self.result["keypoints"])
        self.result = result
        base = next((a for a in (result.get("inspection"), result.get("aligned"), result.get("template"))
                     if a is not None), None)
        if base is not None:
            self.zoom.set_image_size(base.shape[1], base.shape[0])
        if new_image:
            self.zoom.reset()
        # 결함 추출을 하지 않은 영상은 빈 칸에 이유를 적는다.
        empty = (f"{result['badge'][0]} · 결함 추출 안 함" if result.get("candidates") is None else "이미지 없음")
        self.temp_view.set_array(result.get("template"))
        self.aligned_view.set_array(result.get("aligned"), result.get("aligned_note"))
        self.diff_view.set_array(result.get("diff"), empty_text=empty)
        self.result_view.set_array(result.get("inspection"), empty_text=empty)
        self.panel.show_result(result)
        self.result_view.canvas.selected = None
        self.selected_key = None
        for canvas in self._canvases():
            canvas.set_loading(False)
        # 스크린 리더용 결과 요약
        evaluation = result.get("evaluation") or {}
        count = len(result.get("candidates") or [])
        self.result_view.canvas.setAccessibleDescription(
            f"{result['id']}, {result['badge'][0]}, 후보 {count}개"
            + (f", 일치 {evaluation['tp']}, 오검출 {evaluation['fp']}, 미검출 {evaluation['fn']}" if evaluation else ""))
        self.refresh_overlay()
        self.refresh_features()
        self.update_zoom_caption()
        self.set_state(self.state)

    def refresh_features(self, *_):
        # 정합 특징점(K)과 기준↔정합 매칭 선(M)을 현재 영상 기준으로 다시 그린다.
        features = (self.result or {}).get("features") or {}
        reference, shown, inlier = (features.get("reference") or [], features.get("shown") or [],
                                    features.get("inlier") or [])
        show_points = self.feature_check.isChecked()
        # 매칭 안 된 특징점은 저장되어 있지 않아 [특징점]을 켰을 때만 백그라운드로 다시 찾는다.
        keypoints = (self.result or {}).get("keypoints")
        if show_points and self.result and keypoints is None:
            self._find_keypoints()
        keypoints = keypoints or {}
        self.temp_view.canvas.set_features(reference, inlier, show_points, keypoints.get("reference") or [])
        self.aligned_view.canvas.set_features(shown, inlier, show_points, keypoints.get("shown") or [])
        self.feature_links.set_matches(reference, shown, inlier)
        visible = self.link_check.isChecked() and bool(reference)
        self.feature_links.setVisible(visible)
        if visible:
            self.feature_links.raise_()
        # 켜져 있으면 기준 칸 제목 옆에 매칭·내점 수를 적는다.
        # 켜져 있으면 기준 칸 제목 줄에 색 범례와 개수를 보여준다(두 칸 합계가 아니라 매칭 쌍·점 수).
        on = (show_points or self.link_check.isChecked()) and self.result is not None
        self.feature_legend.setVisible(on)
        if on:
            inliers = sum(1 for v in inlier if v)
            items = [(theme.FEATURE_INLIER, theme.FEATURE_POINT_RADIUS, f"정합에 쓴 매칭 {inliers}"),
                     (theme.FEATURE_OUTLIER, theme.FEATURE_POINT_RADIUS, f"버린 매칭 {len(reference) - inliers}")]
            if show_points:
                if keypoints.get("total"):
                    count = len(keypoints.get("reference") or []) + len(keypoints.get("shown") or [])
                    text = f"매칭 안 됨 {count}"
                elif self.keypoint_worker is not None and self.keypoint_worker.isRunning():
                    text = "매칭 안 됨 (찾는 중…)"
                else:
                    text = "매칭 안 됨 (찾지 못함)"
                items.append((theme.FEATURE_UNMATCHED, theme.FEATURE_UNMATCHED_RADIUS, text))
            self.feature_legend.set_items(items)
            total = keypoints.get("total")
            self.feature_legend.setToolTip(
                "청록: 기준·검사 영상에서 짝을 찾았고 RANSAC 정합 계산에 쓰인 점(내점)\n"
                "주황: 짝은 찾았지만 RANSAC이 어긋난다고 보고 버린 점(외점)\n"
                "회색: AKAZE가 찾았지만 짝을 찾지 못한 점\n"
                + (f"특징점 수: 기준 {total[0]} · 검사 {total[1]}" if total else "")
                + ("" if reference else "\n이 영상에는 저장된 매칭이 없습니다"))

    def _find_keypoints(self):
        sample_id = self.result["id"]
        running = self.keypoint_worker
        if running is not None and running.isRunning() and running.result["id"] == sample_id:
            return
        worker = KeypointWorker(self.result)
        worker.done.connect(self._on_keypoints)
        worker.failed.connect(self._on_keypoints_failed)
        self._keep(worker)
        self.keypoint_worker = worker
        worker.start()

    def _on_keypoints(self, sample_id, keypoints):
        if self.result and self.result["id"] == sample_id:
            self.result["keypoints"] = keypoints
            self.refresh_features()

    def _on_keypoints_failed(self, sample_id, detail):
        self.log.add("오류", f"{sample_id} 특징점 찾기 실패: {detail}")
        if self.result and self.result["id"] == sample_id:
            # 같은 영상에서 다시 시도하지 않도록 빈 결과로 둔다.
            self.result["keypoints"] = {}
            self.refresh_features()

    def refresh_overlay(self, *_):
        if not self.result:
            return
        self.result_view.canvas.set_overlay(self.result.get("candidates") or [], self.result.get("gt") or [],
                                            self.result_view.canvas.selected, self.gt_check.isChecked(),
                                            self.result.get("missed") or [])

    def update_zoom_caption(self):
        notes = []
        if self.result and self.result.get("inspection_source") == "original_test_white":
            notes.append("원본 test (흰 바탕)")
        if self.zoom.view is not None:
            notes.append(f"{self.result_view.canvas.zoom_factor():.1f}배 · Esc 전체 보기")
        elif self.result and self.result.get("candidates"):
            notes.append("후보를 고르거나 휠로 확대")
        self.result_view.caption.setText(" · ".join(notes))

    def highlight(self, index):
        self.selected_key = index
        result = self.result or {}
        if index is not None and index < 0:
            # 미검출 정답 행: 해당 정답 BBox로 확대한다.
            rows = result.get("missed_rows") or []
            box = rows[-index - 1]["bbox"] if -index - 1 < len(rows) else None
            self.result_view.canvas.set_overlay(selected=None)
        else:
            self.result_view.canvas.set_overlay(selected=index)
            box = next((c["bbox"] for c in result.get("candidates") or [] if c["index"] == index), None)
        if box is not None:
            # 선택한 후보 주변으로 네 칸을 함께 확대한다.
            self.zoom.focus_box(box, self.result_view.canvas.aspect())

    def on_box_clicked(self, index):
        self.panel.select(index)
        self.highlight(index)

    def on_escape(self):
        # Esc: 로그 바텀시트가 열려 있으면 먼저 닫고, 아니면 전체 보기로 돌아간다.
        if self.log.is_open:
            self.log.set_open(False)
        else:
            self.reset_zoom()

    def reset_zoom(self):
        self.selected_key = None
        self.zoom.reset()
        self.panel.select(None)
        self.result_view.canvas.set_overlay(selected=None)

    # ---------- 검사 ----------
    def start(self):
        sample = self.current_sample()
        if sample is None or not self.start_button.isEnabled():
            return
        self.panel.show_notice("")
        self.panel.show_info("")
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
        self.state = "done"
        self.show_result(result)

    def on_failed(self, message, detail):
        if self.sender() is self.load_worker and self.state == "running":
            return
        self.log.add("오류", detail)
        self.panel.show_notice(message)
        for canvas in self._canvases():
            canvas.set_loading(False)
        self.set_state("error")

    # ---------- 저장 ----------
    def save(self):
        if not self._can_save() or self.state == "running":
            return
        result = self.result
        folder = data.OUTPUT_DIR / result["id"]
        folder.mkdir(parents=True, exist_ok=True)
        image = render_result(result["inspection"], result["candidates"], result.get("gt") or [],
                              self.gt_check.isChecked(), result.get("missed") or [])
        image_path = folder / "result.png"
        image.save(str(image_path))
        verdicts = result.get("verdicts") or {}
        summary = dict(id=result["id"], source=result.get("source"), registration=result["badge"][0],
                       candidate_count=len(result["candidates"]), evaluation=result.get("evaluation"),
                       candidates=[{**{k: v for k, v in c.items() if k != "contours"},
                                    "verdict": verdicts.get(c["index"])} for c in result["candidates"]],
                       missed_gt=result.get("missed") or [])
        (folder / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        relative = folder.relative_to(data.PROJECT_ROOT).as_posix()
        self.log.add("저장", f"{relative}에 result.png·result.json 저장")
        self.panel.show_info(f"저장했습니다: {html.escape(str(relative))} · "
                             f'<a href="{html.escape(str(folder))}" style="color:{theme.ACCENT_PURPLE};">폴더 열기</a>')

    def toggle_maximized(self):
        self.showNormal() if self.isMaximized() else self.showMaximized()

    def changeEvent(self, event):
        # 최대화 상태에 맞춰 버튼 아이콘과 안내 문구를 바꾼다.
        if event.type() == QEvent.WindowStateChange and hasattr(self, "size_grip"):
            maximized = self.isMaximized()
            self.max_button.setIcon(QIcon(str(theme.ASSETS / ("win-restore.svg" if maximized else "win-maximize.svg"))))
            self.max_button.setToolTip("이전 크기로" if maximized else "최대화")
            self.size_grip.setVisible(not maximized)
            # 최대화하면 화면 끝까지 채우도록 그림자 여백을 없앤다.
            self.frame.set_shadow(not maximized)
        super().changeEvent(event)

    def eventFilter(self, obj, event):
        # 상단 바 끌기: 운영체제 창 이동을 써서 화면 가장자리 맞춤(스냅)도 그대로 동작한다.
        if obj in self._drag_widgets:
            if event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                self.windowHandle().startSystemMove()
                return True
            if event.type() == QEvent.MouseButtonDblClick and event.button() == Qt.LeftButton:
                self.toggle_maximized()
                return True
        return super().eventFilter(obj, event)

    def closeEvent(self, event):
        for worker in list(self._old_workers):
            worker.requestInterruption()
            worker.wait(3000)
        super().closeEvent(event)
