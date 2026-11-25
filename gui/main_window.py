"""대시보드 메인 창: 배치와 상태 전환만 담당한다 (pcb-aoi-gui-design 1.6~1.7, 2.0).

검사는 흐름 A(docs/6-5 5절)다: 틀어진 검사 영상 → AKAZE 자동 정합 → 성공하면 정합 영상 모델, 아니면 틀어진 영상
모델(YOLO11s 두 개) → 상자를 틀어진 영상 좌표로 되돌림. 데이터셋 영상은 두 모델의 미리 검출 결과를 자동 정합 판정대로
조합해 바로 보여주고, [다시 검사]와 직접 연 영상은 그 자리에서 정합부터 검사한다(worker.run_pipeline).
신뢰도 임계값을 바꾸면 다시 검출하지 않고 최종 결함·판정만 다시 계산한다.
"""

import html
import json
from collections import Counter
from pathlib import Path

from PySide6.QtCore import QEvent, QRect, QSize, QStringListModel, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QCompleter, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QSizeGrip,
                               QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)

from . import data, theme
from .widgets.compare_view import CompareView
from .widgets import focus_ring
from .widgets.motion import AnimatedComboBox, SegmentedThumb, ZoomTransition
from .widgets.error_gallery import ErrorGallery
from .widgets.image_view import ALL_LEGEND, OVERLAY_LEGEND, RESULT_LEGEND, ImageView, Legend, ZoomState, render_result
from .widgets.log_panel import LogPanel
from .widgets.result_panel import ResultPanel
from .widgets.window_frame import ShadowFrame
from .worker import (IndexWorker, InspectWorker, MSG_NO_MODEL, ThumbWorker, collect_errors, judge, overlay_image,
                     suspect_counts, yolo)

# 1.7 화면 상태: 배지 문구, 배지 색, [검사 시작], [중지], 진행 바(None=숨김)
STATES = {
    "idle": ("대기 중", "info", True, False, None),
    "running": ("검사 중…", "info", False, True, 0),
    "done": ("검사 완료", "ok", True, False, 100),
    "error": ("오류 발생", "failed", True, False, None),
}
IMAGE_FILTER = "영상 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
NARROW_TOPBAR = 1500   # 창 폭이 이보다 좁으면 상단 바의 [저장] 글자와 상태 문구를 숨긴다


def _vrule():
    line = QFrame()
    line.setObjectName("VRule")
    line.setFixedSize(1, 24)
    return line


def _relative(path):
    path = Path(path)
    return path.relative_to(data.PROJECT_ROOT).as_posix() if path.is_relative_to(data.PROJECT_ROOT) else str(path)


SEARCH_PLACEHOLDER = "영상 ID 검색 (숫자 일부도 가능)"
SEARCH_ERROR_MS = 2500   # 검색 실패 안내를 검색 칸에 보여주는 시간


class MainWindow(QMainWindow):
    def __init__(self, dataset=data.DEFAULT_DATASET, runs=data.DEFAULT_RUNS):
        super().__init__()
        # 포커스 테두리는 Tab·단축키로 들어온 포커스에만 그린다(창이 열릴 때 첫 버튼에 생기는 자동 포커스 제외).
        focus_ring.install(QApplication.instance())
        # 윈도우 기본 제목줄을 없애고, 창 이동·최소화·최대화·닫기는 상단 바가 맡는다.
        # 작업 표시줄에는 프로그램 이름이 보이도록 제목은 남겨 둔다.
        self.setWindowTitle("PCB AOI")
        self.setWindowFlag(Qt.FramelessWindowHint, True)
        # 창 둘레 그림자를 그리려고 창 배경을 투명하게 둔다(내용은 Root가 칠한다).
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        shadow = 2 * theme.WINDOW_SHADOW_MARGIN
        self.setMinimumSize(theme.MIN_WIDTH + shadow, theme.MIN_HEIGHT + shadow)
        # runs: 모델별 학습 폴더의 상위 폴더(training/<모델>/yolo_날짜시간). model_runs: 모델 → 고른 학습 폴더
        # context: 흐름 A 검사에 필요한 두 모델의 학습 폴더·manifest (워커에 넘긴다)
        self.dataset, self.runs, self.manifest = Path(dataset), Path(runs), None
        self.model_runs, self.context = {}, None
        self.samples, self.visible, self.result, self.judged = [], [], None, None
        self.cache = {}      # 영상 ID → dict(detections, time_ms, device): 한 번 검출한 후보
        self.summary = {}    # 영상 ID → (오검출 수, 미검출 수): 현재 임계값 기준
        self.worker, self.index_worker, self.thumb_worker, self._old_workers = None, None, None, set()
        self.thumbs = {}            # 오류 모아보기 썸네일 (thumb_key → (영상, BBox))
        self.indexed = False
        self.state = "idle"
        self.zoom = ZoomState()

        # ---------- 상단 바: 로고 · 영상 탐색 · 열기 | 보기 전환 · 정답 · 저장 · 검사 · 상태 ----------
        top = QFrame()
        top.setObjectName("TopBar")
        top.setFixedHeight(theme.TOPBAR_HEIGHT)
        logo = QFrame()
        logo.setObjectName("LogoMark")
        logo.setFixedSize(16, 16)
        title = QLabel("PCB AOI")
        title.setObjectName("AppTitle")
        self.filter_combo = AnimatedComboBox()
        for name, _ in data.FILTERS:
            self.filter_combo.addItem(name)
        self.filter_combo.setToolTip("영상 목록 필터 (오검출·미검출은 전체 검출이 끝나면 선택 가능)")
        self.filter_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.filter_combo.setMinimumContentsLength(9)
        self.combo = AnimatedComboBox()
        # 좁은 창(1280)에서도 버튼과 겹치지 않도록 글자 수 기준으로 줄어들게 한다.
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(15)
        self.combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo.setMaximumWidth(380)
        # ID(숫자)를 직접 입력해 찾을 수 있게 한다. 자동 완성은 현재 필터가 아니라 전체 영상(test·val·직접 연 영상)에서
        # 포함 검색하고, 고르면 필요할 때 필터까지 바꿔 이동한다(find_id).
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.NoInsert)
        self.id_model = QStringListModel(self)
        search = QCompleter(self.id_model, self)
        search.setFilterMode(Qt.MatchContains)
        search.setCaseSensitivity(Qt.CaseInsensitive)
        search.setCompletionMode(QCompleter.PopupCompletion)
        search.setMaxVisibleItems(12)
        self.combo.setCompleter(search)
        search.activated.connect(lambda _text: QTimer.singleShot(0, self.find_id))
        self.combo.lineEdit().addAction(QIcon(str(theme.ASSETS / "search.svg")), QLineEdit.LeadingPosition)
        self.combo.lineEdit().setPlaceholderText(SEARCH_PLACEHOLDER)
        self.combo.setToolTip("영상 검색·선택 (Ctrl+F). ID 숫자 일부를 입력하면 전체 영상에서 후보가 나오고, "
                              "Enter로 이동합니다. 다른 분할의 영상이면 필터도 함께 바뀝니다")
        self.prev_button, self.next_button, self.open_button = QPushButton(), QPushButton(), QPushButton()
        for button, icon, tip in ((self.prev_button, "chevron-left.svg", "이전 영상 (A)"),
                                  (self.next_button, "chevron-right.svg", "다음 영상 (D)"),
                                  (self.open_button, "folder.svg", "데이터셋 밖의 영상 파일을 열어 검사 (Ctrl+O)")):
            button.setObjectName("Icon")
            button.setIcon(QIcon(str(theme.ASSETS / icon)))
            button.setIconSize(QSize(16, 16))
            button.setToolTip(tip)

        segmented = QFrame()
        segmented.setObjectName("Segmented")
        self.view_inspect = QPushButton("검사")
        self.view_gallery = QPushButton("오류 모음")
        self.view_compare = QPushButton("모델 비교")
        self.view_inspect.setToolTip("검사 결과 4분할 보기 (Ctrl+1)")
        self.view_gallery.setToolTip("모든 영상의 오검출·종류 오류·미검출을 썸네일로 모아 보기 (Ctrl+2)")
        self.view_compare.setToolTip("재분할 모델 성능과 공식 분할 비교 결과(참고) 표 (Ctrl+3)")
        views = QButtonGroup(self)
        seg = QHBoxLayout(segmented)
        seg.setContentsMargins(3, 3, 3, 3)
        seg.setSpacing(2)
        for index, button in enumerate((self.view_inspect, self.view_gallery, self.view_compare)):
            button.setCheckable(True)
            views.addButton(button, index)
            seg.addWidget(button)
        self.view_inspect.setChecked(True)
        # 선택된 쪽의 흰 칸은 버튼 뒤에서 미끄러져 움직인다(버튼 자체는 투명).
        self.view_thumb = SegmentedThumb(segmented, views)
        self.gt_check = QCheckBox("정답 표시")
        self.gt_check.setToolTip("정답(GT) BBox를 초록 점선으로 표시 (G). 미검출 정답은 항상 표시")
        self.save_button = QPushButton("저장")
        self.save_button.setIcon(QIcon(str(theme.ASSETS / "save.svg")))
        self.save_button.setToolTip("결과 영상과 JSON을 outputs/dashboard에 저장 (Ctrl+S)")
        # [다시 검사]와 [중지]는 한 버튼: 검사 중에는 같은 자리에서 [중지]가 된다.
        # 영상을 고르면 자동으로 검출하므로 이 버튼은 저장된 결과를 버리고 같은 영상을 다시 검출한다.
        self.start_button = QPushButton("다시 검사")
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
        bar.addWidget(self.open_button)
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
        self.test_view = ImageView("검사 (test)", self.zoom)
        self.all_view = ImageView("전체 후보", self.zoom, draw_boxes="all", legend=ALL_LEGEND,
                                  legend_name="범례: 빨간 실선 임계값 이상, 주황 점선 임계값 미만")
        self.result_view = ImageView("결과 (YOLO11s)", self.zoom, draw_boxes="result", legend=RESULT_LEGEND,
                                     legend_name="범례: 빨간 실선 결함, 초록 점선 정답, 초록 이름표 미검출")
        # 기준·검사 겹쳐 보기: 검사 칸을 temp와 test를 겹친 영상으로 바꾼다.
        self.overlay_check = QCheckBox("temp 겹쳐 보기")
        self.overlay_check.setToolTip("검사 칸에 기준(temp)과 검사(test)를 겹쳐 차이를 색으로 표시 (V)\n"
                                      "파랑: 기준에만 있는 배선(끊김·결손), 노랑: 검사에만 있는 배선(붙음·돌기·잔동), "
                                      "진한 회색: 둘 다 있는 배선")
        self.overlay_legend = Legend(OVERLAY_LEGEND)
        self.overlay_legend.setAccessibleName("겹쳐 보기 범례: 파랑 기준에만 있는 배선, 노랑 검사에만 있는 배선")
        self.overlay_legend.hide()
        self.test_view.add_control(self.overlay_legend)
        self.test_view.add_control(self.overlay_check)
        workbench = QWidget()
        workbench.setObjectName("Workbench")
        workbench.setAttribute(Qt.WA_StyledBackground, True)
        grid = QGridLayout(workbench)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(theme.CELL_GAP)
        grid.addWidget(self.temp_view, 0, 0)
        grid.addWidget(self.test_view, 0, 1)
        grid.addWidget(self.all_view, 1, 0)
        grid.addWidget(self.result_view, 1, 1)
        # 칸 제목 줄의 조작 위젯(겹쳐 보기)과 상관없이 네 칸을 같은 크기로 둔다.
        for i in (0, 1):
            grid.setColumnStretch(i, 1)
            grid.setRowStretch(i, 1)
        self.gallery = ErrorGallery()
        self.compare_view = CompareView()
        self.center = QStackedWidget()
        self.center.addWidget(workbench)
        self.center.addWidget(self.gallery)
        self.center.addWidget(self.compare_view)
        self.zoom_transition = ZoomTransition(self.center)

        self.panel = ResultPanel()
        self.panel.setAttribute(Qt.WA_StyledBackground, True)
        self.log = LogPanel()
        # 데이터 폴더는 자주 바꾸지 않으므로 상태 줄에 둔다.
        self.folder_button = QPushButton("")
        self.folder_button.setObjectName("Link")
        self.folder_button.setIcon(QIcon(str(theme.ASSETS / "folder.svg")))
        self.folder_button.setToolTip("검출 데이터셋 폴더 바꾸기 (manifest.json이 있는 DeepPCB-warped-detection)")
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

        # 임계값을 끌 때마다 전체 영상 집계를 다시 하지 않도록 잠깐 기다렸다가 한 번만 한다.
        self._threshold_timer = QTimer(self)
        self._threshold_timer.setSingleShot(True)
        self._threshold_timer.setInterval(200)
        self._threshold_timer.timeout.connect(self.refresh_summary)

        self.folder_button.clicked.connect(self.choose_folder)
        self.filter_combo.currentIndexChanged.connect(self.apply_filter)
        self.filter_combo.activated.connect(self._mark_filter_touched)
        self.combo.currentIndexChanged.connect(self.select_index)
        # 좁은 칸에서도 ID(글자 앞부분)가 보이도록 커서를 맨 앞에 둔다.
        self.combo.currentIndexChanged.connect(lambda *_: self.combo.lineEdit().setCursorPosition(0))
        self.combo.lineEdit().returnPressed.connect(self.find_id)
        # 검색 실패 표시 중에 다시 입력을 시작하면 표시를 바로 푼다.
        self.combo.lineEdit().textEdited.connect(
            lambda *_: self.combo.property("invalid") and (self._set_search_invalid(False),
                                                           self.combo.lineEdit().setPlaceholderText(SEARCH_PLACEHOLDER)))
        self.prev_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(1))
        self.open_button.clicked.connect(self.open_file)
        self.start_button.clicked.connect(lambda: self.stop() if self.state == "running" else self.start())
        self.save_button.clicked.connect(self.save)
        self.gt_check.toggled.connect(self.refresh_overlay)
        self.views = views
        views.idClicked.connect(self.set_view)
        self.overlay_check.toggled.connect(self.refresh_test_view)
        self.gallery.item_chosen.connect(self.go_to)
        self.panel.candidate_selected.connect(self.highlight)
        self.panel.threshold_changed.connect(self.on_threshold)
        self.panel.open_folder.connect(lambda path: QDesktopServices.openUrl(QUrl.fromLocalFile(path)))
        self.result_view.canvas.candidate_clicked.connect(self.on_box_clicked)
        self.zoom.changed.connect(self.update_zoom_caption)

        # 키보드: 마우스로 누를 때는 포커스를 가져가지 않고(테두리가 남지 않게) Tab으로만 이동한다.
        for widget in (self.prev_button, self.next_button, self.open_button, self.view_inspect, self.view_gallery,
                       self.view_compare, self.gt_check, self.overlay_check, self.save_button, self.start_button,
                       self.folder_button, self.log.toggle):
            widget.setFocusPolicy(Qt.TabFocus)
        # 스크린 리더용 이름 (아이콘만 있는 버튼 포함)
        for widget, name in ((self.filter_combo, "영상 필터"), (self.combo, "검사 영상 선택"),
                             (self.prev_button, "이전 영상"), (self.next_button, "다음 영상"),
                             (self.open_button, "영상 파일 열기"),
                             (self.save_button, "결과 저장"), (self.gt_check, "정답 표시"),
                             (self.view_inspect, "검사 보기"), (self.view_gallery, "오류 모아보기"),
                             (self.view_compare, "모델 비교 보기"), (self.overlay_check, "기준 영상 겹쳐 보기"),
                             (self.folder_button, "데이터 폴더 바꾸기"), (self.log.toggle, "로그 펼치기")):
            widget.setAccessibleName(name)
        # 탭 순서 = 화면 순서 (상단 바 왼쪽 → 오른쪽 → 임계값 → 결함 목록 → 상태 줄)
        order = [self.filter_combo, self.combo, self.prev_button, self.next_button, self.open_button,
                 self.view_inspect, self.view_gallery, self.view_compare, self.gt_check, self.save_button,
                 self.start_button, self.overlay_check,
                 self.panel.reset_button, self.panel.slider, self.panel.table, self.panel.fold,
                 self.folder_button, self.log.toggle]
        for first, second in zip(order, order[1:]):
            QWidget.setTabOrder(first, second)

        # 단축키: A/D 영상 이동(방향키는 쓰지 않음), Space 다음 의심 결함, F5 다시 검사, Ctrl+S 저장, Ctrl+O 열기, G 정답 표시,
        # [ / ] 임계값, 0 임계값 되돌리기, +/- 확대·축소, Shift+방향키 확대 영역 이동, Esc 전체 보기
        aspect = lambda: self.result_view.canvas.aspect()  # noqa: E731
        shortcuts = [(Qt.Key_A, lambda: self.step(-1)), (Qt.Key_D, lambda: self.step(1)),
                     (Qt.Key_Space, self.next_suspect), (Qt.Key_F5, self.start), (QKeySequence.Save, self.save),
                     (QKeySequence.Open, self.open_file),
                     (Qt.Key_G, self.gt_check.toggle), (Qt.Key_V, self.overlay_check.toggle),
                     (Qt.Key_Escape, self.on_escape),
                     (Qt.Key_BracketLeft, lambda: self.panel.step_threshold(-1)),
                     (Qt.Key_BracketRight, lambda: self.panel.step_threshold(1)),
                     (Qt.Key_0, self.panel.reset_threshold),
                     # 보기 전환 버튼 묶음은 Tab으로 선택된 쪽만 가므로 단축키로도 바꿀 수 있게 한다.
                     ("Ctrl+1", self.view_inspect.click), ("Ctrl+2", self.view_gallery.click),
                     ("Ctrl+3", self.view_compare.click), ("Ctrl+F", self.focus_search),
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
            (["Ctrl", "F"], "영상 ID 검색"), (["A", "D"], "이전·다음 영상"), (["Space"], "다음 의심 결함"),
            (["[", "]"], "임계값 내리기·올리기"), (["0"], "임계값 val 선택값으로"),
            (["F5"], "다시 검사"), (["Ctrl", "O"], "영상 파일 열기"), (["Ctrl", "S"], "저장"),
            (["G"], "정답 표시"), (["V"], "temp 겹쳐 보기"), (["Ctrl", "1/2/3"], "검사·오류 모음·모델 비교"),
            (["+", "-"], "확대·축소 (휠)"), (["Shift", "←↑↓→"], "영역 이동"),
            (["Esc"], "전체 보기 · 로그 닫기"),
        ])
        # _pending_key: 영상을 불러온 뒤 확대할 항목 ("suspect" = 첫 의심 항목, 정수 = 목록 선택 값)
        self.selected_key, self._pending_key, self._filter_touched = None, None, False

        threshold, source = data.gui_threshold(self.dataset)
        self.panel.blockSignals(True)
        self.panel.set_default_threshold(threshold, source.name if source else None)
        self.panel.blockSignals(False)
        self.compare_view.show_compare(data.load_compare(), data.load_resplit_compare())
        self.set_state("idle")
        self.load_model_info()
        self.load_dataset(self.dataset)
        if threshold is None:
            self.log.add("오류", f"{_relative(data.COMPARISON_DIR)}에서 YOLO11s 비교 결과를 찾지 못해 임계값 0.50을 씁니다")
        else:
            self.log.add("로드", f"신뢰도 임계값 {threshold:.2f} (val F1 최대, {_relative(source)})")

    def resizeEvent(self, event):
        # 오른쪽 패널 폭: 창 폭의 24% (340~460px)
        super().resizeEvent(event)
        width = int(min(max(self.width() * theme.PANEL_RATIO, theme.PANEL_MIN), theme.PANEL_MAX))
        self.panel.setFixedWidth(width)
        # 좁은 창(1280 부근)에서는 상단 바가 넘치지 않게 [저장]은 아이콘만, 상태는 점만 둔다(문구는 툴팁).
        narrow = self.width() < NARROW_TOPBAR
        self.save_button.setText("" if narrow else "저장")
        self.state_text.setVisible(not narrow)
        # 보기 전환도 좁으면 짧은 이름을 쓴다(툴팁에 전체 이름).
        for button, full, short in ((self.view_gallery, "오류 모음", "오류"), (self.view_compare, "모델 비교", "비교")):
            button.setText(short if narrow else full)

    # ---------- 상태 ----------
    def set_state(self, state):
        self.state = state
        text, color, start, stop, progress = STATES[state]
        for label in (self.state_dot, self.state_text):
            label.setProperty("state", color)
            label.style().unpolish(label)
            label.style().polish(label)
        self.state_text.setText(text)
        self.state_dot.setToolTip(text)
        running = state == "running"
        # 검사 중에는 같은 버튼이 [중지]가 된다.
        self.start_button.setText("중지" if running else "다시 검사")
        self.start_button.setAccessibleName("검사 중지" if running else "다시 검사")
        self.start_button.setProperty("running", running)
        self.start_button.style().unpolish(self.start_button)
        self.start_button.style().polish(self.start_button)
        usable = start and self.current_sample() is not None and self.context is not None
        self.start_button.setEnabled(stop if running else usable)
        self.start_button.setToolTip("검사 중지" if running else
                                     ("이 영상을 정합부터 다시 검사 (F5)" if self.context is not None else MSG_NO_MODEL))
        for widget in (self.folder_button, self.filter_combo, self.combo, self.prev_button, self.next_button,
                       self.open_button):
            widget.setEnabled(not running)
        self.save_button.setEnabled(not running and self.result is not None)
        self.log.set_progress(progress is not None, progress or 0)

    # ---------- 데이터 ----------
    def load_model_info(self):
        # 흐름 A의 두 모델: 모델마다 가장 최근 완료된 학습 폴더(6-4 predict와 같은 규칙)
        self.model_runs = {}
        rows = [("검사 흐름", "AKAZE 자동 정합 → 성공: 정합 영상 모델 · 그 밖: 틀어진 영상 모델")]
        for variant in data.MODEL_VARIANTS:
            try:
                run = yolo.select_run(self.runs / variant)
            except FileNotFoundError as exc:
                self.log.add("오류", f"{exc} ({_relative(self.runs / variant)})")
                rows.append((data.ROUTE_TEXT[variant], "학습 폴더 없음"))
                continue
            summary = data.read_json(run / "summary.json")
            self.model_runs[variant] = run
            mAP50 = (summary.get("val_metrics") or {}).get("metrics/mAP50(B)")
            rows.append((data.ROUTE_TEXT[variant], f"{Path(summary['model']).stem} · {_relative(run)}"
                         + (f" · val mAP50 {mAP50:.3f}" if mAP50 is not None else "")))
            self.log.add("로드", f"{data.ROUTE_TEXT[variant]} {Path(summary['model']).stem} ({_relative(run)})")
            if not (run / summary.get("best_checkpoint", "")).is_file():
                # Colab에서 학습한 경우 가중치가 이 PC에 없을 수 있다. 미리 검출 결과로만 표시한다.
                self.log.add("오류", f"가중치 {summary.get('best_checkpoint')}가 없어 다시 검사·직접 연 영상 검사는 "
                                    f"할 수 없습니다 (Drive에서 받아 {_relative(run)} 아래에 두세요)")
        rows += [("최소 신뢰도", f"{yolo.MINIMUM_SCORE} (이 값 미만은 후보에서 제외)"),
                 ("평가 기준", f"IoU {data.EVAL_IOU} 이상 · 종류 일치 · 틀어진 영상 좌표 정답")]
        self.panel.set_model_info(rows)
        if len(self.model_runs) < len(data.MODEL_VARIANTS):
            self.panel.show_notice(MSG_NO_MODEL)

    def load_dataset(self, dataset):
        self.dataset = Path(dataset)
        self.folder_button.setText(f"데이터: {_relative(self.dataset)}")
        if self.index_worker and self.index_worker.isRunning():
            self.index_worker.requestInterruption()
        files = [s for s in self.samples if s.split == "file"]
        self.cache = {k: v for k, v in self.cache.items() if k in {s.id for s in files}}
        self.summary, self.result, self.indexed = {}, None, False
        self._set_filter_enabled("suspect", False)
        try:
            self.manifest, samples = data.load_samples(self.dataset)
        except (OSError, ValueError, KeyError) as exc:
            self.manifest, samples = None, []
            self.log.add("오류", f"검출 데이터셋을 읽지 못했습니다: {type(exc).__name__}: {exc}")
        self.samples = samples + files
        self._update_id_model()
        if not samples:
            self.visible = []
            self.combo.clear()
            self.panel.clear("검출 데이터셋(manifest.json)이 없습니다. 상태 줄의 데이터 폴더를 바꾸세요.")
            self.set_state("error")
            return
        # 흐름 A 준비: 두 모델의 학습 폴더와 manifest. 정합 영상 모델 manifest는 해시 확인·자동 정합 기록에 쓴다.
        self.context = None
        try:
            aligned = data.detection_experiment.load_manifest(data.ALIGNED_DATASET, verify_files=False)
            if len(self.model_runs) == len(data.MODEL_VARIANTS):
                self.context = dict(runs=self.model_runs,
                                    manifests={"warped_inverse_H": self.manifest, "aligned_H": aligned})
        except (OSError, ValueError, KeyError) as exc:
            self.log.add("오류", f"정합 영상 데이터셋을 읽지 못했습니다: {type(exc).__name__}: {exc}")
        # 두 모델의 미리 검출 결과를 자동 정합 판정대로 조합해 캐시로 쓴다(450장을 다시 검출하지 않는다).
        if self.context is not None:
            try:
                saved, saved_paths = data.load_system_cache(self.context["runs"], self.context["manifests"])
            except (OSError, ValueError, KeyError) as exc:
                saved, saved_paths = {}, []
                self.log.add("오류", f"미리 검출 결과를 읽지 못했습니다: {type(exc).__name__}: {exc}")
            ids = {s.id for s in samples}
            self.cache.update({k: v for k, v in saved.items() if k in ids})
            routes = Counter(v["route"] for k, v in saved.items() if k in ids)
            self.log.add("로드", f"미리 검출 결과 {sum(routes.values())}장 · 자동 정합 배정 "
                                f"정합 영상 모델 {routes['aligned_H']} · 틀어진 영상 모델 {routes['warped_inverse_H']}"
                                f" ({', '.join(_relative(p) for p in saved_paths)})")
        counts = {s: sum(x.split == s for x in samples) for s in ("val", "test")}
        self.log.add("로드", f"데이터셋 {self.dataset.name} · test {counts['test']}장 · val {counts['val']}장")
        self.apply_filter()
        # 필터용 집계: 모든 영상을 백그라운드로 미리 검출한다.
        if self.context is not None:
            self.index_worker = IndexWorker(samples, self.context, set(self.cache))
            self.index_worker.item.connect(self.on_index_item)
            self.index_worker.log.connect(self.log.add)
            self.index_worker.progress.connect(self.on_index_progress)
            self.index_worker.finished_all.connect(self.on_indexed)
            self._keep(self.index_worker)
            self.index_worker.start()

    def _set_filter_enabled(self, key, enabled):
        index = [k for _, k in data.FILTERS].index(key)
        self.filter_combo.model().item(index).setEnabled(enabled)

    def _filter_item(self, key):
        return self.filter_combo.model().item([k for _, k in data.FILTERS].index(key))

    def _mark_filter_touched(self, *_):
        self._filter_touched = True

    def _counts(self, sample):
        cached = self.cache.get(sample.id)
        if cached is None or sample.record is None:
            return None
        return suspect_counts(cached["detections"], data.truth_boxes(sample.record), self.panel.threshold())

    def on_index_item(self, sample_id, cached):
        if self.sender() is not self.index_worker:
            return
        self.cache.setdefault(sample_id, cached)
        sample = next((s for s in self.visible if s.id == sample_id), None)
        if sample is not None:
            self.summary[sample_id] = self._counts(sample)
            self.combo.setItemText(self.visible.index(sample), self._item_text(sample))

    def on_index_progress(self, done, total):
        if self.sender() is self.index_worker:
            self._filter_item("suspect").setText(f"오검출·미검출 있음 (검출 중 {done}/{total})")

    def on_indexed(self, failed):
        if self.sender() is not self.index_worker:
            return
        self.indexed = True
        self.refresh_summary(log=False)
        times = [c["time_ms"] for c in self.cache.values()]
        suspect = sum(1 for v in self.summary.values() if v and (v[0] or v[1]))
        self.log.add("평가", f"영상 {len(self.cache)}장 검출 완료 · 평균 {sum(times) / max(len(times), 1):.0f} ms · "
                            f"오검출·미검출 있는 영상 {suspect}장" + (f" · 실패 {failed}장" if failed else ""))
        item = self._filter_item("suspect")
        item.setText(data.FILTERS[item.row()][0])
        self._set_filter_enabled("suspect", True)
        self.set_state(self.state)
        if not self._filter_touched and self.state != "running":
            # 검토자가 먼저 볼 영상(오검출·미검출 있음)으로 기본 필터를 바꾼다.
            self.filter_combo.setCurrentIndex(item.row())
            self.log.add("평가", "기본 필터를 '오검출·미검출 있음'으로 바꿨습니다 (Space: 다음 의심 결함)")

    def refresh_summary(self, log=True):
        # 현재 임계값으로 모든 영상의 오검출·미검출 수를 다시 센다(다시 검출하지 않음).
        self.summary = {s.id: self._counts(s) for s in self.samples if s.id in self.cache}
        key = data.FILTERS[self.filter_combo.currentIndex()][1]
        if key == "suspect":
            self.apply_filter()
        else:
            for row, sample in enumerate(self.visible):
                self.combo.setItemText(row, self._item_text(sample))
        self.refresh_gallery()
        if log and self.indexed:
            suspect = sum(1 for v in self.summary.values() if v and (v[0] or v[1]))
            self.log.add("평가", f"임계값 {self.panel.threshold():.2f} · 오검출·미검출 있는 영상 {suspect}장")

    def _matches(self, sample, key):
        if key == "suspect":
            counts = self.summary.get(sample.id)
            return bool(counts and (counts[0] or counts[1]))
        return sample.split == key

    def _item_text(self, sample):
        parts = [sample.id, data.SPLIT_TEXT.get(sample.split, sample.split)]
        counts = self.summary.get(sample.id)
        if counts:
            parts += [f"{name} {value}" for name, value in zip(("오검출", "미검출"), counts) if value]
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
            hint = "Ctrl+O로 영상 파일을 여세요." if key == "file" else "필터를 바꾸세요."
            self.show_empty(f"'{self.filter_combo.currentText()}' 조건에 맞는 영상이 없습니다. {hint}")
            return
        if not (keep and self.result and self.result["id"] == current.id):
            self.select_index(self.combo.currentIndex())
        else:
            self.set_state(self.state)

    def show_empty(self, message):
        # 필터 결과가 없으면 이전 영상을 지우고 안내만 남긴다.
        self.result, self.judged = None, None
        for canvas in self._canvases():
            canvas.set_loading(False)
        self.zoom.reset()
        for view in (self.temp_view, self.test_view, self.all_view, self.result_view):
            view.set_array(None, empty_text="표시할 영상 없음")
        self.result_view.canvas.set_overlay([], [], None, missed=[])
        self.all_view.canvas.set_overlay([], low=[])
        self.panel.clear(message)
        self.log.add("로드", message)
        self.update_zoom_caption()
        self.set_state("idle")

    def _update_id_model(self):
        # 검색 자동 완성 후보: "ID · 분할" (전체 영상)
        self.id_model.setStringList([f"{s.id} · {data.SPLIT_TEXT.get(s.split, s.split)}" for s in self.samples])

    def focus_search(self):
        # Ctrl+F: 검색 칸으로 가서 글자를 모두 골라 두어 바로 새 ID를 입력할 수 있게 한다.
        if self.center.currentIndex() != 0:
            self.set_view(0)
        edit = self.combo.lineEdit()
        edit.setFocus(Qt.ShortcutFocusReason)
        edit.selectAll()

    def find_id(self):
        # 입력한 ID(일부도 가능)로 이동한다. 필터에 없으면 그 영상의 분할 필터로 바꿔서 찾는다.
        text = self.combo.lineEdit().text().strip().split(" ")[0]
        if not text:
            return
        if self.state == "running":
            return
        for pool, reset_filter in ((self.visible, False), (self.samples, True)):
            match = next((s for s in pool if s.id == text), None) or next((s for s in pool if text in s.id), None)
            if match:
                if reset_filter:
                    self._filter_touched = True
                    self.filter_combo.setCurrentIndex([k for _, k in data.FILTERS].index(match.split))
                self.combo.setCurrentIndex([s.id for s in self.visible].index(match.id))
                self._set_search_invalid(False)
                self.combo.lineEdit().setText(self.combo.itemText(self.combo.currentIndex()))
                self.combo.lineEdit().setCursorPosition(0)
                return
        self.log.add("로드", f"ID '{text}'를 찾을 수 없습니다")
        # 로그만으로는 놓치기 쉬워 검색 칸 자체에 표시한다. 툴팁은 Enter 키를 떼는 순간 닫혀 쓰지 않는다.
        # 칸을 비우고 안내 문구를 보여주며(포커스는 그대로라 바로 다시 입력 가능), 테두리를 실패 색으로 바꾼다.
        edit = self.combo.lineEdit()
        edit.clear()
        edit.setPlaceholderText(f"없는 ID: {text}")   # 좁은 칸(1280 창)에서도 잘리지 않게 짧게 쓴다
        self._set_search_invalid(True)
        QTimer.singleShot(SEARCH_ERROR_MS, self._reset_search)

    def _set_search_invalid(self, invalid):
        if bool(self.combo.property("invalid")) != invalid:
            self.combo.setProperty("invalid", invalid)
            self.combo.style().unpolish(self.combo)
            self.combo.style().polish(self.combo)

    def _reset_search(self):
        # 안내를 지우고, 새로 입력한 글자가 없으면 현재 영상 이름으로 되돌린다.
        # (입력 가능한 선택 칸의 currentText()는 입력 칸 글자이므로 목록 항목 글자를 쓴다.)
        self._set_search_invalid(False)
        edit = self.combo.lineEdit()
        edit.setPlaceholderText(SEARCH_PLACEHOLDER)
        if not edit.text() and self.combo.currentIndex() >= 0:
            edit.setText(self.combo.itemText(self.combo.currentIndex()))
            edit.setCursorPosition(0)

    def _suspects(self):
        # 영상 안의 의심 항목 순서: 오검출·종류 오류 결함, 그다음 미검출 정답
        verdicts = (self.judged or {}).get("verdicts") or {}
        keys = [c["index"] for c in (self.judged or {}).get("final", []) if verdicts.get(c["index"]) in ("오검출", "종류 오류")]
        return keys + [-(j + 1) for j in range(len((self.judged or {}).get("missed", [])))]

    def next_suspect(self):
        # Space: 현재 영상의 다음 오검출·미검출로, 없으면 다음 의심 영상의 첫 항목으로 이동한다.
        if self.state == "running" or not self.result:
            return
        keys = self._suspects()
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
            counts = self.summary.get(sample.id)
            if counts and (counts[0] or counts[1]) and sample.id != self.result["id"]:
                self._pending_key = "suspect"
                self.combo.setCurrentIndex(ids.index(sample.id))
                return
        self.log.add("평가", "더 볼 오검출·미검출이 없습니다" + ("" if self.indexed else " (전체 검출 중)"))

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "검출 데이터셋 폴더 선택", str(self.dataset))
        if folder:
            self.load_dataset(folder)

    def open_file(self):
        # 데이터셋 밖의 영상을 열어 검사한다(정답이 없어 판정은 -).
        if self.state == "running":
            return
        path, _ = QFileDialog.getOpenFileName(self, "검사할 영상 열기", str(data.PROJECT_ROOT / "dataset"), IMAGE_FILTER)
        if not path:
            return
        sample = data.file_sample(path)
        self.samples = [s for s in self.samples if not (s.split == "file" and s.id == sample.id)] + [sample]
        self._update_id_model()
        self.cache.pop(sample.id, None)
        self._filter_touched = True
        file_row = [k for _, k in data.FILTERS].index("file")
        self.filter_combo.blockSignals(True)
        self.filter_combo.setCurrentIndex(file_row)
        self.filter_combo.blockSignals(False)
        self.log.add("로드", f"영상 파일 {_relative(path)}")
        self.apply_filter()
        self.combo.setCurrentIndex([s.id for s in self.visible].index(sample.id))

    def step(self, delta):
        if self.visible and self.state != "running":
            self.combo.setCurrentIndex((self.combo.currentIndex() + delta) % len(self.visible))

    def current_sample(self):
        index = self.combo.currentIndex()
        return self.visible[index] if 0 <= index < len(self.visible) else None

    def select_index(self, *_):
        sample = self.current_sample()
        if sample is None:
            return
        # 검사 중에 다른 영상을 고르면(필터 변경·오류 모음 이동) 앞의 검사를 끊고 새 영상을 검사한다.
        # 끊긴 워커의 결과는 on_inspected에서 sender로 걸러진다.
        if self.state == "running" and self.worker is not None:
            self.worker.requestInterruption()
        self.inspect(sample, force=False)

    def _canvases(self):
        return [v.canvas for v in (self.temp_view, self.test_view, self.all_view, self.result_view)]

    def _show_loading(self, sample_id):
        # 150ms 안에 끝나지 않으면 네 칸을 흐리게 덮어 이전 영상이 남아 보이지 않게 한다.
        if self.state == "running" and not (self.result and self.result["id"] == sample_id):
            for canvas in self._canvases():
                canvas.set_loading(True)

    def _keep(self, worker):
        # 끝나기 전에 다른 영상을 고른 워커도 끝날 때까지 참조를 유지한다.
        self._old_workers.add(worker)
        worker.finished.connect(lambda w=worker: self._old_workers.discard(w))

    # ---------- 검사 ----------
    def inspect(self, sample, force):
        if self.context is None and sample.id not in self.cache:
            self.panel.show_notice(MSG_NO_MODEL)
            self.set_state("error")
            return
        self.panel.show_notice("")
        self.panel.show_info("")
        self.panel.show_loading(sample.id)
        cached = None if force else self.cache.get(sample.id)
        self.set_state("running")
        if force:
            self.log.add("로드", f"{sample.id} 다시 검사")
        self.worker = InspectWorker(sample, self.context, cached)
        self.worker.log.connect(self.log.add)
        self.worker.progress.connect(lambda value: self.log.set_progress(True, value))
        self.worker.done.connect(self.on_inspected)
        self.worker.failed.connect(self.on_failed)
        self._keep(self.worker)
        self.worker.start()
        QTimer.singleShot(150, lambda sid=sample.id: self._show_loading(sid))

    def start(self):
        sample = self.current_sample()
        if sample is None or not self.start_button.isEnabled() or self.state == "running":
            return
        self.inspect(sample, force=True)

    def stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            self.log.add("로드", "검사를 중지했습니다")
        for canvas in self._canvases():
            canvas.set_loading(False)
        self.set_state("idle")

    def on_inspected(self, result):
        if self.sender() is not self.worker or self.state != "running":
            return
        self.cache[result["id"]] = {k: result.get(k) for k in ("detections", "time_ms", "device", "time_label",
                                                               "route", "status", "reason", "registration_ms")}
        sample = result["sample"]
        if sample.split != "file":
            self.summary[sample.id] = self._counts(sample)
        self.state = "done"
        self.show_result(result)
        pending, self._pending_key = self._pending_key, None
        # Space로 넘어온 영상이면 첫 의심 항목을, 오류 모음에서 고른 영상이면 그 항목을 바로 확대한다.
        keys = self._suspects() if pending == "suspect" else ([pending] if pending is not None else [])
        if keys:
            self.panel.select(keys[0])
            self.highlight(keys[0])
        self._play_zoom()

    def _play_zoom(self):
        # 배치·다시 그리기가 끝난 다음 검사 화면을 캡처해 확대 전환을 재생한다.
        if self.zoom_transition.is_holding():
            QTimer.singleShot(0, lambda: self.zoom_transition.play(self.center.widget(0).grab()))

    def on_failed(self, message, detail):
        if self.sender() is not self.worker:
            return
        self.log.add("오류", detail)
        self.panel.show_notice(message)
        for canvas in self._canvases():
            canvas.set_loading(False)
        self.set_state("error")
        self._play_zoom()

    # ---------- 결과 표시 ----------
    def show_result(self, result):
        new_image = not self.result or self.result["id"] != result["id"]
        self.result = result
        image = result["inspection"]
        self.zoom.set_image_size(image.shape[1], image.shape[0])
        if new_image:
            self.zoom.reset()
        empty = "직접 연 영상은 기준 영상이 없습니다" if result["sample"].split == "file" else "이미지 없음"
        self.temp_view.set_array(result.get("template"), result.get("template_note"), empty_text=empty)
        self.refresh_test_view()
        self.all_view.set_array(image)
        self.result_view.set_array(image)
        for canvas in self._canvases():
            canvas.set_loading(False)
        self.selected_key = None
        self.rejudge()
        self.set_state(self.state)

    def refresh_test_view(self, *_):
        # 검사 칸: 평소에는 검사 영상, [temp 겹쳐 보기]를 켜면 기준과 검사를 겹친 영상
        if not self.result:
            return
        result, on = self.result, self.overlay_check.isChecked()
        template = result.get("template")
        if on and template is not None:
            if result.get("overlay") is None:
                result["overlay"] = overlay_image(template, result["inspection"],
                                                  theme.OVERLAY_TEMP_ONLY, theme.OVERLAY_TEST_ONLY)
            self.test_view.set_title("겹쳐 보기 (temp + test)")
            self.test_view.set_array(result["overlay"])
        else:
            self.test_view.set_title("검사 (test)")
            # 설명: 흐름 A 배정 (예: 정합 성공 → 정합 영상 모델), 직접 연 영상은 파일 경로도
            note = data.route_text(result)
            if result["sample"].split == "file":
                note = " · ".join(t for t in (note, _relative(result["sample"].image)) if t)
            if on:
                note = "기준 영상이 없어 겹쳐 볼 수 없습니다"
            self.test_view.set_array(result["inspection"], note)
        self.overlay_legend.setVisible(on and template is not None)

    # ---------- 오류 모아보기 ----------
    def set_view(self, index):
        previous = self.center.currentIndex()
        # 탭 전환 애니메이션: 확대 전환이 이미 덮고 있으면(오류 모음 썸네일) 그쪽에 맡긴다.
        slide = previous != index and not self.zoom_transition.isVisible() and self.isVisible()
        if slide:
            self.zoom_transition.hold(self.center.currentWidget().grab(), QRect(), self.center.currentWidget().grab,
                                      mode="slide", direction=1 if index > previous else -1)
        self.center.setCurrentIndex(index)
        self.views.button(index).setChecked(True)
        if index == 1:
            self.refresh_gallery()
        if slide:
            # 새 화면의 배치·내용 채우기가 끝난 다음 캡처해 재생한다.
            QTimer.singleShot(0, lambda: self.zoom_transition.play(self.center.currentWidget().grab()))

    def refresh_gallery(self, *_):
        # 오류 모음을 보고 있을 때만 다시 모은다(임계값을 끄는 동안 매번 649장을 판정하지 않게).
        if self.center.currentIndex() != 1:
            return
        samples = [s for s in self.samples if s.split != "file"]
        # 임계값·검출 결과가 그대로면 다시 모으지 않는다(탭 전환 때마다 450장 판정에 약 60ms가 걸려 전환이 늦어짐).
        # 다시 검사하면 캐시 항목이 새 dict로 바뀌므로 항목의 id로 바뀜을 안다.
        signature = (self.panel.threshold(), self.indexed, tuple(map(id, self.cache.values())),
                     tuple(s.id for s in samples))
        if signature != getattr(self, "_gallery_signature", None):
            self._gallery_signature = signature
            items = collect_errors(samples, self.cache, self.panel.threshold())
            done = sum(1 for s in samples if s.id in self.cache)
            status = f"임계값 {self.panel.threshold():.2f}"
            if not self.indexed:
                status += f" · 전체 검출 중 {done}/{len(samples)}장 (끝나면 모두 보입니다)"
            self.gallery.set_items(items, status)
        missing = self.gallery.missing_thumbs()
        if missing and not (self.thumb_worker and self.thumb_worker.isRunning()):
            self.thumb_worker = ThumbWorker(missing)
            self.thumb_worker.done.connect(self.on_thumbs)
            self._keep(self.thumb_worker)
            self.thumb_worker.start()

    def on_thumbs(self, thumbs):
        self.thumbs.update(thumbs)
        self.gallery.set_thumbs(self.thumbs)
        # 만드는 동안 임계값이 바뀌어 새로 생긴 항목이 있으면 이어서 만든다.
        if self.gallery.missing_thumbs():
            QTimer.singleShot(0, self.refresh_gallery)

    def go_to(self, sample_id, key):
        # 오류 모음에서 고른 항목: 검사 보기로 돌아가 그 영상의 해당 결함(또는 미검출 정답)으로 확대한다.
        if self.state == "running":
            return
        # 확대 전환: 지금의 오류 모음 화면을 덮어 두고, 검사 화면이 준비되면 썸네일 자리에서 커지게 한다.
        if self.center.currentIndex() == 1 and getattr(self.gallery, "chosen_rect", None) is not None:
            self.zoom_transition.hold(self.gallery.grab(), self.gallery.chosen_rect, self.center.widget(0).grab)
        self.set_view(0)
        if self.result and self.result["id"] == sample_id:
            self.panel.select(key)
            self.highlight(key)
            self._play_zoom()
            return
        sample = next((s for s in self.samples if s.id == sample_id), None)
        if sample is None:
            return
        if sample.id not in [s.id for s in self.visible]:
            self._filter_touched = True
            self.filter_combo.setCurrentIndex([k for _, k in data.FILTERS].index(sample.split))
        self._pending_key = key
        self.combo.setCurrentIndex([s.id for s in self.visible].index(sample.id))

    def rejudge(self):
        # 현재 임계값으로 최종 결함과 판정을 다시 계산해 패널·칸에 반영한다.
        if not self.result:
            return
        self.judged = judge(self.result["detections"], self.result.get("gt"), self.panel.threshold())
        self.panel.show_result(self.result, self.judged)
        if self.selected_key is not None:
            self.panel.select(self.selected_key)
        self.all_view.caption.setText(f"신뢰도 {yolo.MINIMUM_SCORE} 이상 {len(self.result['detections'])}개")
        evaluation = self.judged.get("evaluation") or {}
        self.result_view.canvas.setAccessibleDescription(
            f"{self.result['id']}, 결함 {len(self.judged['final'])}개"
            + (f", 일치 {evaluation['tp']}, 오검출 {evaluation['fp']}, 미검출 {evaluation['fn']}" if evaluation else ""))
        self.result_view.set_title(f"결과 ({self.panel.threshold():.2f} 이상)")
        self.refresh_overlay()
        self.update_zoom_caption()

    def on_threshold(self, value):
        # 임계값이 바뀌면 결함 번호가 다시 매겨지므로 선택을 푼다(확대 영역은 그대로 둔다).
        self.selected_key = None
        self.rejudge()
        self._threshold_timer.start()

    def refresh_overlay(self, *_):
        if not self.judged:
            return
        selected = self.selected_key if self.selected_key is not None and self.selected_key >= 0 else None
        self.result_view.canvas.set_overlay(self.judged["final"], self.result.get("gt") or [], selected,
                                            self.gt_check.isChecked(), self.judged["missed"])
        self.all_view.canvas.set_overlay(self.judged["final"], low=self.judged["low"])

    def update_zoom_caption(self):
        if self.zoom.view is not None:
            text = f"{self.result_view.canvas.zoom_factor():.1f}배 · Esc 전체 보기"
        elif self.judged and self.judged["final"]:
            text = "결함을 고르거나 휠로 확대"
        else:
            text = ""
        self.result_view.caption.setText(text)

    def highlight(self, index):
        self.selected_key = index
        judged = self.judged or {}
        if index is not None and index < 0:
            # 미검출 정답 행: 해당 정답 BBox로 확대한다.
            rows = judged.get("missed") or []
            box = rows[-index - 1] if -index - 1 < len(rows) else None
            self.result_view.canvas.set_overlay(selected=None)
        else:
            self.result_view.canvas.set_overlay(selected=index)
            box = next((c["bbox"] for c in judged.get("final") or [] if c["index"] == index), None)
        if box is not None:
            # 선택한 결함 주변으로 네 칸을 함께 확대한다.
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

    # ---------- 저장 ----------
    def save(self):
        if not self.result or not self.judged or self.state == "running":
            return
        result, judged = self.result, self.judged
        folder = data.OUTPUT_DIR / result["id"]
        folder.mkdir(parents=True, exist_ok=True)
        image = render_result(result["inspection"], judged["final"], result.get("gt") or [],
                              self.gt_check.isChecked(), judged["missed"])
        image_path = folder / "result.png"
        image.save(str(image_path))
        verdicts = judged["verdicts"]
        summary = dict(id=result["id"], split=result["sample"].split, image=str(result["sample"].image),
                       model=_relative(self.model_runs[result["route"]]) if result.get("route") in self.model_runs
                       else None, route=result.get("route"), alignment_status=result.get("status"),
                       threshold=self.panel.threshold(),
                       minimum_score=yolo.MINIMUM_SCORE, iou=data.EVAL_IOU, time_ms=result["time_ms"],
                       device=result["device"], defect_count=len(judged["final"]), evaluation=judged["evaluation"],
                       defects=[{**c, "verdict": verdicts.get(c["index"])} for c in judged["final"]],
                       missed_gt=[dict(bbox=m[:4], class_name=data.CLASS_NAMES[int(m[4])]) for m in judged["missed"]],
                       below_threshold=judged["low"])
        (folder / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        relative = _relative(folder)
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
