"""오른쪽 결과 패널: 정합 배지, 후보 개수·종류 요약, 후보 목록(판정 포함), 설정값 (1.5, 1.9)."""

from collections import Counter

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
                               QSizePolicy, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from .. import data, theme

# 읽기 전용으로 보여줄 3-3 설정값: (옵션 이름, 표시 이름, 단위)
OPTION_ROWS = [("diff_threshold", "차영상 임계값", ""), ("min_area", "최소 면적", "px"),
               ("open_size", "열림 크기", "px"), ("box_pad", "BBox 여백", "px"),
               ("merge_gap", "병합 간격", "px"), ("nms_iou", "중복 제거 겹침(IoU)", ""),
               ("border_erode", "가장자리 제외", "px"), ("iou", "평가 겹침(IoU)", "")]
COLUMNS = ["번호", "종류", "판정", "위치\n(x1,y1,x2,y2)", "면적\n(px)"]
VERDICT_STATE = {"일치": "ok", "오검출": "failed", "미검출": "failed"}
NARROW_WIDTH = 420   # 패널이 이보다 좁으면 위치 열을 숨기고 툴팁으로 보여준다
SHORTCUT_MIN_HEIGHT = 760   # 패널이 이보다 낮으면 단축키 안내를 숨겨 후보 목록 자리를 지킨다


def missed_key(position):
    # 미검출 정답 행의 선택 값: 후보 index(0 이상)와 겹치지 않도록 음수를 쓴다.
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


class ResultPanel(QFrame):
    candidate_selected = Signal(object)   # 후보 index 또는 None
    open_folder = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("SidePanel")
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
        self.table.setAccessibleName("결함 후보 목록")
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
        # 번호·판정·위치·면적은 내용 폭, 종류는 남은 폭을 쓴다(최소 창 크기에서만 말줄임).
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.setTextElideMode(Qt.ElideRight)
        self.table.itemSelectionChanged.connect(self._on_select)
        # 포커스 테두리는 키보드(Tab)로 들어왔을 때만 보인다. 마우스로 누르면 포커스는 받되 테두리는 숨긴다.
        self.table.installEventFilter(self)

        # 설정값은 자주 보지 않으므로 접어 둔다.
        self.fold = QToolButton()
        self.fold.setObjectName("Fold")
        self.fold.setText("설정값 (읽기 전용)")
        self.fold.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.fold.setArrowType(Qt.RightArrow)
        self.fold.setCheckable(True)
        self.fold.setFocusPolicy(Qt.TabFocus)
        self.fold.setAccessibleName("설정값 펼치기·접기")
        self.fold.toggled.connect(self._toggle_options)
        self.options_box = QWidget()
        self.options = QGridLayout(self.options_box)
        self.options.setContentsMargins(0, 0, 0, 0)
        self.options.setHorizontalSpacing(12)
        self.options.setVerticalSpacing(2)
        self.option_values = {}
        for row, (key, name, _) in enumerate(OPTION_ROWS):
            label, value = QLabel(name), QLabel("-")
            label.setObjectName("Caption")
            value.setObjectName("Caption")
            self.options.addWidget(label, row // 2, (row % 2) * 2)
            self.options.addWidget(value, row // 2, (row % 2) * 2 + 1)
            self.option_values[key] = value
        self.model_caption = QLabel("")
        self.model_caption.setObjectName("Caption")
        self.options.addWidget(self.model_caption, len(OPTION_ROWS) // 2, 0, 1, 4)
        self.options_box.hide()

        layout = QVBoxLayout(self)
        pad = theme.PANEL_PADDING_PX
        layout.setContentsMargins(pad, pad, pad, pad - 6)
        layout.setSpacing(6)
        layout.addLayout(head)
        layout.addLayout(badge_row)
        layout.addSpacing(6)
        layout.addWidget(self.notice)
        layout.addWidget(self.info)
        layout.addSpacing(10)
        layout.addWidget(self.count)
        layout.addWidget(self.summary)
        layout.addWidget(self.evaluation)
        layout.addSpacing(8)
        layout.addWidget(self.table, 1)
        # 후보 목록이 없을 때 빈 공간을 대신 차지해 위쪽 항목이 늘어나지 않게 한다.
        self.empty_space = QWidget()
        self.empty_space.hide()
        layout.addWidget(self.empty_space, 1)
        # 단축키 안내: 후보 목록 아래 빈 곳에 둔다. 패널이 낮으면(최소 창 크기) 후보 목록을 위해 숨긴다.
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
        layout.addWidget(self.fold)
        layout.addWidget(self.options_box)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # 면적은 툴팁으로만, 위치는 패널이 좁을 때 툴팁으로 보여준다.
        self.table.setColumnHidden(4, True)
        self.table.setColumnHidden(3, self.width() < NARROW_WIDTH)
        self.shortcut_box.setVisible(self.height() >= SHORTCUT_MIN_HEIGHT)

    def eventFilter(self, obj, event):
        if obj is self.table and event.type() in (QEvent.FocusIn, QEvent.FocusOut):
            keyboard = (event.type() == QEvent.FocusIn
                        and event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason))
            if self.table.property("keyFocus") != keyboard:
                self.table.setProperty("keyFocus", keyboard)
                self.table.style().unpolish(self.table)
                self.table.style().polish(self.table)
        return super().eventFilter(obj, event)

    def set_shortcuts(self, items):
        """단축키 안내: 한 줄에 (키 · 설명) 하나씩. 두 묶음으로 나누면 좁은 패널에서 설명이 잘린다."""
        for row, (keys, text) in enumerate(items):
            col = 0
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
            self.shortcuts.addLayout(key_box, row, col)
            self.shortcuts.addWidget(label, row, col + 1)
        self.shortcuts.setColumnStretch(1, 1)

    def _toggle_options(self, opened):
        self.fold.setArrowType(Qt.DownArrow if opened else Qt.RightArrow)
        self.options_box.setVisible(opened)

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
        self.source.setText("불러오는 중…")

    def show_result(self, result):
        self.id_label.setText(result["id"])
        self.source.setText(result.get("source", ""))
        text, state, note = result["badge"]
        set_badge(self.badge, text, state)
        self.badge.show()
        self.badge_note.setText(note or "")
        candidates = result.get("candidates")
        verdicts = result.get("verdicts") or {}
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.table.setVisible(candidates is not None)
        self.empty_space.setVisible(candidates is None)
        if candidates is None:
            self.count.setText("결함 후보 없음")
            reason = result.get("blocked") or result.get("skip_reason")
            # 원인 다음에 할 일을 함께 알려준다.
            self.summary.setText((reason or "이 영상은 결함 추출 대상이 아닙니다.")
                                 + " ←/→로 다른 영상을 보거나 필터에서 '정합 양호'를 고르세요.")
            self.evaluation.setText(f"정답 {len(result['gt'])}개" if result.get("gt") else "")
        else:
            self.count.setText(f"후보 {len(candidates)}개")
            kinds = Counter(c.get("class_name") or "-" for c in candidates)
            self.summary.setText(" · ".join(f"{k} {v}" for k, v in kinds.most_common()) or "후보 없음")
            evaluation = result.get("evaluation")
            if evaluation:
                self.evaluation.setText(f"정답 {len(result['gt'])}개 · 일치 {evaluation['tp']} · "
                                        f"오검출 {evaluation['fp']} · 미검출 {evaluation['fn']}")
            else:
                self.evaluation.setText("정답 라벨 없음 (판정 -)")
            # 행: 후보 전체 + 미검출 정답 (미검출은 번호 대신 '정답')
            rows = [(candidate["index"], str(candidate["index"] + 1), candidate,
                     verdicts.get(candidate["index"], "-"), f"{candidate['area_pixels']:,}")
                    for candidate in candidates]
            rows += [(missed_key(j), "-", missed, "미검출", "-")
                     for j, missed in enumerate(result.get("missed_rows") or [])]
            self.table.setRowCount(len(rows))
            for row, (key, number, box, verdict, area) in enumerate(rows):
                x1, y1, x2, y2 = box["bbox"]
                values = [number, data.kind_text(box), verdict, f"{x1},{y1},{x2},{y2}", area]
                tip = f"{number} · {values[1]} · {verdict} · 위치 {values[3]} · 면적 {area}px"
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setData(Qt.UserRole, key)
                    item.setToolTip(tip)
                    if col == 0:
                        item.setTextAlignment(Qt.AlignCenter)
                    elif col == 4:
                        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    if col == 2 and verdict in VERDICT_STATE:
                        # 판정은 글자(일치/오검출/미검출) + 상태 색 점. 색만으로 구분하지 않는다.
                        item.setIcon(dot_icon(VERDICT_STATE[verdict]))
                    self.table.setItem(row, col, item)
        self.table.blockSignals(False)
        options = result.get("options")
        for key, _, unit in OPTION_ROWS:
            value = getattr(options, key, None) if options else None
            self.option_values[key].setText("-" if value is None else f"{value}{unit}")
        model = getattr(options, "classifier", None) if options else None
        self.model_caption.setText("분류 모델: model.yml" if model else "분류 모델 없음 (종류 -)")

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
