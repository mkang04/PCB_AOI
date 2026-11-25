"""오른쪽 결과 패널: 판정 배지, 신뢰도 임계값, 결함 개수·종류 요약, 결함 목록(판정 포함), 모델 정보 (1.5, 1.9)."""

from collections import Counter

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QSizePolicy, QSlider, QTableWidget, QTableWidgetItem, QToolButton,
                               QVBoxLayout, QWidget)

from .. import data, theme
from .motion import Collapsible

COLUMNS = ["번호", "종류", "신뢰도", "판정", "위치\n(x1,y1,x2,y2)"]
VERDICT_STATE = {"일치": "ok", "종류 오류": "review", "오검출": "failed", "미검출": "failed"}
NARROW_WIDTH = 420   # 패널이 이보다 좁으면 위치 열을 숨기고 툴팁으로 보여준다
SHORTCUT_MIN_HEIGHT = 760   # 패널이 이보다 낮으면 단축키 안내를 숨겨 결함 목록 자리를 지킨다
SLIDER_STEP = 0.05   # 임계값 슬라이더 간격 (6-3이 val에서 시험한 0.05 간격과 같다)


def missed_key(position):
    # 미검출 정답 행의 선택 값: 결함 index(0 이상)와 겹치지 않도록 음수를 쓴다.
    return -(position + 1)


_DOTS = {}


def dot_icon(state):
    # 판정 옆에 붙이는 8px 상태 색 점 (글자는 기본색으로 두어 선택 행에서도 대비를 지킨다)
    if state not in _DOTS:
        pixmap = QPixmap(12, 12)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(theme.STATUS[state][0]))
        painter.drawEllipse(2, 2, 8, 8)
        painter.end()
        _DOTS[state] = QIcon(pixmap)
    return _DOTS[state]


def set_badge(label, text, state):
    label.setText(text)
    label.setProperty("state", state)
    label.style().unpolish(label)
    label.style().polish(label)


def box_text(bbox):
    return ",".join(str(round(v)) for v in bbox[:4])


class ResultPanel(QFrame):
    candidate_selected = Signal(object)   # 결함 index 또는 None
    threshold_changed = Signal(float)
    open_folder = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("SidePanel")
        self.default_threshold = None
        # 맨 위에 영상 ID를 한 번만 보여준다.
        self.id_label = QLabel("")
        self.id_label.setObjectName("PanelId")
        self.source = QLabel("")
        self.source.setObjectName("Caption")
        head = QHBoxLayout()
        head.addWidget(self.id_label)
        head.addStretch(1)
        head.addWidget(self.source)

        self.badge = QLabel("")
        self.badge.setObjectName("Badge")
        self.badge_note = QLabel("")
        self.badge_note.setObjectName("Caption")
        badge_row = QHBoxLayout()
        badge_row.addWidget(self.badge)
        badge_row.addWidget(self.badge_note, 1)

        self.notice = QLabel("")
        self.notice.setObjectName("Notice")
        self.notice.setWordWrap(True)
        self.notice.hide()
        self.info = QLabel("")
        self.info.setObjectName("Info")
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.RichText)
        self.info.linkActivated.connect(self.open_folder)
        self.info.hide()

        # 신뢰도 임계값: 바꾸면 다시 검출하지 않고 저장된 후보에서 최종 결함만 다시 고른다.
        threshold_title = QLabel("신뢰도 임계값")
        threshold_title.setObjectName("SectionTitle")
        self.threshold_value = QLabel("-")
        self.threshold_value.setObjectName("Count")
        self.reset_button = QPushButton("")
        self.reset_button.setObjectName("Link")
        self.reset_button.setFocusPolicy(Qt.TabFocus)
        self.reset_button.clicked.connect(self.reset_threshold)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setObjectName("Threshold")
        self.slider.setRange(1, 19)   # 0.05 ~ 0.95
        self.slider.setPageStep(2)
        self.slider.setAccessibleName("신뢰도 임계값")
        self.slider.valueChanged.connect(self._on_slider)
        title_row = QHBoxLayout()
        title_row.addWidget(threshold_title)
        title_row.addStretch(1)
        title_row.addWidget(self.reset_button)
        value_row = QHBoxLayout()
        value_row.addWidget(self.threshold_value)
        value_row.addSpacing(8)
        value_row.addWidget(self.slider, 1)

        self.count = QLabel("")
        self.count.setObjectName("Count")
        self.summary = QLabel("")
        self.summary.setObjectName("Caption")
        self.summary.setWordWrap(True)
        self.evaluation = QLabel("")
        self.evaluation.setObjectName("Caption")
        self.evaluation.setWordWrap(True)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setObjectName("Candidates")
        self.table.setAccessibleName("결함 목록")
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setTabKeyNavigation(False)
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.setFrameShape(QFrame.NoFrame)
        header = self.table.horizontalHeader()
        # 번호·신뢰도·판정·위치는 내용 폭, 종류는 남은 폭을 쓴다(최소 창 크기에서만 말줄임).
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.setTextElideMode(Qt.ElideRight)
        self.table.itemSelectionChanged.connect(self._on_select)
        # 포커스 테두리는 키보드(Tab)로 들어왔을 때만 보인다. 마우스로 누르면 포커스는 받되 테두리는 숨긴다.
        self.table.installEventFilter(self)

        # 모델 정보는 자주 보지 않으므로 접어 둔다.
        self.fold = QToolButton()
        self.fold.setObjectName("Fold")
        self.fold.setText("모델 정보 (읽기 전용)")
        self.fold.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.fold.setArrowType(Qt.RightArrow)
        self.fold.setCheckable(True)
        self.fold.setFocusPolicy(Qt.TabFocus)
        self.fold.setAccessibleName("모델 정보 펼치기·접기")
        self.fold.toggled.connect(self._toggle_options)
        self.options_box = QWidget()
        self.options = QGridLayout(self.options_box)
        self.options.setContentsMargins(0, 0, 0, 0)
        self.options.setHorizontalSpacing(12)
        self.options.setVerticalSpacing(2)
        self.options_box.hide()
        self.options_motion = Collapsible(self.options_box)

        layout = QVBoxLayout(self)
        pad = theme.PANEL_PADDING_PX
        layout.setContentsMargins(pad, pad, pad, pad - 6)
        layout.setSpacing(6)
        layout.addLayout(head)
        layout.addLayout(badge_row)
        layout.addSpacing(6)
        layout.addWidget(self.notice)
        layout.addWidget(self.info)
        layout.addSpacing(8)
        layout.addLayout(title_row)
        layout.addLayout(value_row)
        layout.addSpacing(10)
        layout.addWidget(self.count)
        layout.addWidget(self.summary)
        layout.addWidget(self.evaluation)
        layout.addSpacing(8)
        layout.addWidget(self.table, 1)
        # 결함 목록이 없을 때 빈 공간을 대신 차지해 위쪽 항목이 늘어나지 않게 한다.
        self.empty_space = QWidget()
        self.empty_space.hide()
        layout.addWidget(self.empty_space, 1)
        # 단축키 안내: 결함 목록 아래 빈 곳에 둔다. 패널이 낮으면(최소 창 크기) 결함 목록을 위해 숨긴다.
        self.shortcut_box = QWidget()
        box = QVBoxLayout(self.shortcut_box)
        box.setContentsMargins(0, 8, 0, 6)
        box.setSpacing(6)
        title = QLabel("단축키")
        title.setObjectName("SectionTitle")
        self.shortcuts = QGridLayout()
        self.shortcuts.setContentsMargins(0, 0, 0, 0)
        self.shortcuts.setHorizontalSpacing(8)
        self.shortcuts.setVerticalSpacing(3)
        box.addWidget(title)
        box.addLayout(self.shortcuts)
        layout.addWidget(self.shortcut_box)
        # 모델 정보와 단축키 안내는 아래쪽 자리를 번갈아 쓴다(둘 다 펼치면 결함 목록이 반 줄까지 줄어든다).
        self.shortcut_motion = Collapsible(self.shortcut_box)
        self.shortcut_motion.opened = True
        layout.addWidget(self.fold)
        layout.addWidget(self.options_box)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # 위치는 패널이 좁을 때 툴팁으로 보여준다.
        self.table.setColumnHidden(4, self.width() < NARROW_WIDTH)
        self._sync_shortcuts(animate=False)

    def eventFilter(self, obj, event):
        if obj is self.table and event.type() in (QEvent.FocusIn, QEvent.FocusOut):
            keyboard = (event.type() == QEvent.FocusIn
                        and event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason))
            if self.table.property("keyFocus") != keyboard:
                self.table.setProperty("keyFocus", keyboard)
                self.table.style().unpolish(self.table)
                self.table.style().polish(self.table)
        return super().eventFilter(obj, event)

    # ---------- 임계값 ----------
    def set_default_threshold(self, value, source):
        """val에서 고른 임계값을 기본값으로 둔다. value가 None이면 0.5를 쓰고 출처 없음을 표시한다."""
        self.default_threshold = value if value is not None else .5
        self.reset_button.setText(f"val 선택값 {self.default_threshold:.2f}" if value is not None
                                  else "기본 0.50 (비교 결과 없음)")
        self.reset_button.setToolTip(f"val 결과({source})에서 F1이 가장 높은 임계값으로 되돌리기 (0)"
                                     if source else "비교 결과가 없어 0.50을 씁니다")
        self.reset_threshold()

    def reset_threshold(self):
        if self.default_threshold is not None:
            self.slider.setValue(round(self.default_threshold / SLIDER_STEP))

    def threshold(self):
        return round(self.slider.value() * SLIDER_STEP, 2)

    def _on_slider(self, _):
        value = self.threshold()
        self.threshold_value.setText(f"{value:.2f}")
        self.slider.setToolTip(f"신뢰도 {value:.2f} 이상만 최종 결함 ([ / ] 키로 {SLIDER_STEP} 씩)")
        self.threshold_changed.emit(value)

    def step_threshold(self, delta):
        self.slider.setValue(self.slider.value() + delta)

    # ---------- 단축키·모델 정보 ----------
    def set_shortcuts(self, items):
        """단축키 안내: 한 줄에 (키 · 설명) 하나씩. 두 묶음으로 나누면 좁은 패널에서 설명이 잘린다."""
        for row, (keys, text) in enumerate(items):
            key_box = QHBoxLayout()
            key_box.setContentsMargins(0, 0, 0, 0)
            key_box.setSpacing(3)
            for key in keys:
                cap = QLabel(key)
                cap.setObjectName("Kbd")
                cap.setAlignment(Qt.AlignCenter)
                # 키 글자는 줄이지 않는다(좁으면 설명 쪽이 줄어든다).
                cap.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                key_box.addWidget(cap)
            key_box.addStretch(1)
            label = QLabel(text)
            label.setObjectName("Caption")
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            self.shortcuts.addLayout(key_box, row, 0)
            self.shortcuts.addWidget(label, row, 1)
        self.shortcuts.setColumnStretch(1, 1)

    def set_model_info(self, rows):
        # rows: (이름, 값) 목록. 두 열로 보여준다.
        while self.options.count():
            item = self.options.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for row, (name, value) in enumerate(rows):
            label, text = QLabel(name), QLabel(str(value))
            label.setObjectName("Caption")
            text.setObjectName("Caption")
            text.setWordWrap(True)
            self.options.addWidget(label, row, 0)
            self.options.addWidget(text, row, 1)
        self.options.setColumnStretch(1, 1)

    def _toggle_options(self, opened):
        self.fold.setArrowType(Qt.DownArrow if opened else Qt.RightArrow)
        self.options_motion.set_open(opened)
        # 단축키 안내는 같은 시간 동안 반대로 접히거나 펼쳐져 결함 목록 높이가 거의 그대로 유지된다.
        self._sync_shortcuts(animate=True)

    def _sync_shortcuts(self, animate):
        """단축키 안내 표시: 패널이 충분히 높고(SHORTCUT_MIN_HEIGHT) 모델 정보가 접혀 있을 때만 보인다."""
        wanted = self.height() >= SHORTCUT_MIN_HEIGHT and not self.fold.isChecked()
        if animate:
            if wanted != self.shortcut_motion.opened:
                self.shortcut_motion.set_open(wanted)
            return
        if self.shortcut_motion.running():
            return
        self.shortcut_motion.opened = wanted
        self.shortcut_box.setMaximumHeight(16777215)
        self.shortcut_box.setVisible(wanted)

    # ---------- 결과 ----------
    def show_notice(self, text):
        self.notice.setText(text or "")
        self.notice.setVisible(bool(text))

    def show_info(self, html):
        self.info.setText(html or "")
        self.info.setVisible(bool(html))

    def clear(self, message):
        # 표시할 영상이 없을 때(필터 결과 0장) 이전 결과를 지우고 안내만 남긴다.
        self.id_label.setText("")
        self.source.setText("")
        self.badge.hide()
        self.badge_note.setText("")
        self.count.setText("표시할 영상 없음")
        self.summary.setText(message)
        self.evaluation.setText("")
        self.table.setRowCount(0)
        self.table.hide()
        self.empty_space.show()

    def show_loading(self, sample_id):
        self.source.setText("검사 중…")

    def show_result(self, result, judged):
        """result: 워커 결과(영상·후보·정답), judged: worker.judge 결과(최종 결함·판정)."""
        self.id_label.setText(result["id"])
        self.source.setText(f"{result.get('time_label', '검출')} {result['time_ms']:.0f} ms · {result['device']}")
        final, verdicts = judged["final"], judged["verdicts"]
        gt = result.get("gt")
        # 영상 판정 배지: 최종 결함이 없으면 양품, 있으면 불량
        set_badge(self.badge, f"불량 {len(final)}개" if final else "양품", "failed" if final else "ok")
        self.badge.show()
        split = data.SPLIT_TEXT.get(result["sample"].split, result["sample"].split)
        # SPLIT_TEXT의 '직접 연 영상'은 이미 '영상'으로 끝나므로 덧붙이지 않는다.
        split_text = split if split.endswith("영상") else f"{split} 영상"
        self.badge_note.setText(split_text + (f" · 정답 {len(gt)}개" if gt is not None else " · 정답 없음"))
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.table.show()
        self.empty_space.hide()
        self.count.setText(f"결함 {len(final)}개")
        kinds = Counter(c["class_name"] for c in final)
        self.summary.setText(" · ".join(f"{k} {v}" for k, v in kinds.most_common()) +
                             f"{' · ' if kinds else ''}임계값 미만 후보 {len(judged['low'])}개")
        evaluation = judged.get("evaluation")
        if evaluation:
            wrong = sum(1 for v in verdicts.values() if v == "종류 오류")
            f1 = evaluation.get("f1")
            self.evaluation.setText(
                f"정답 {len(gt)}개 · 일치 {evaluation['tp']} · "
                + (f"종류 오류 {wrong} · " if wrong else "")
                + f"오검출 {evaluation['fp'] - wrong} · 미검출 {evaluation['fn']}"
                + (f" · F1 {f1:.3f}" if f1 is not None else ""))
        else:
            self.evaluation.setText("정답 라벨 없음 (판정 -)")
        # 행: 최종 결함 전체 + 미검출 정답 (미검출은 번호 대신 '-')
        rows = [(c["index"], str(c["index"] + 1), c, f"{c['score']:.2f}", verdicts.get(c["index"], "-"))
                for c in final]
        rows += [(missed_key(j), "-", dict(bbox=m[:4], class_name=data.CLASS_NAMES[int(m[4])]), "-", "미검출")
                 for j, m in enumerate(judged["missed"])]
        self.table.setRowCount(len(rows))
        for row, (key, number, box, score, verdict) in enumerate(rows):
            values = [number, data.kind_text(box), score, verdict, box_text(box["bbox"])]
            tip = f"{number} · {values[1]} · 신뢰도 {score} · {verdict} · 위치 {values[4]}"
            if verdict == "종류 오류":
                tip += "\n위치는 정답과 겹치지만 종류가 달라 클래스 일치 기준으로는 오검출입니다"
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.UserRole, key)
                item.setToolTip(tip)
                if col == 0:
                    item.setTextAlignment(Qt.AlignCenter)
                elif col == 2:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if col == 3 and verdict in VERDICT_STATE:
                    # 판정은 글자 + 상태 색 점. 색만으로 구분하지 않는다.
                    item.setIcon(dot_icon(VERDICT_STATE[verdict]))
                self.table.setItem(row, col, item)
        self.table.blockSignals(False)

    def select(self, index):
        self.table.blockSignals(True)
        self.table.clearSelection()
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).data(Qt.UserRole) == index:
                self.table.selectRow(row)
                self.table.scrollToItem(self.table.item(row, 0))
                break
        self.table.blockSignals(False)

    def _on_select(self):
        items = self.table.selectedItems()
        self.candidate_selected.emit(items[0].data(Qt.UserRole) if items else None)
