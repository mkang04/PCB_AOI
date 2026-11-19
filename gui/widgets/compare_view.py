"""모델 비교 보기: 6-3 검출기 비교 결과(summary.csv) 표 (상단 바 [모델 비교]로 4분할 영역과 전환)."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHeaderView, QLabel, QScrollArea, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .. import data, theme


class CompareView(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setObjectName("ComparePage")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.page = QWidget()
        self.page.setObjectName("ComparePage")
        self.layout_ = QVBoxLayout(self.page)
        self.layout_.setContentsMargins(24, 24, 24, 24)
        self.layout_.setSpacing(16)
        self.setWidget(self.page)

    def _clear(self):
        while self.layout_.count():
            item = self.layout_.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def show_compare(self, tables):
        self._clear()
        if not tables:
            card = QLabel("outputs/detector_comparison에 비교 결과(summary.csv)가 없습니다. "
                          "6-3_compare_detectors.py compare를 먼저 실행하세요.")
            card.setObjectName("Caption")
            card.setWordWrap(True)
            self.layout_.addWidget(card)
        # 최근 비교를 위에 둔다.
        for table in reversed(tables):
            self.layout_.addWidget(self._card(table))
        self.layout_.addStretch(1)

    def _card(self, table):
        card = QFrame()
        card.setObjectName("CompareCard")
        layout = QVBoxLayout(card)
        pad = theme.PANEL_PADDING_PX
        layout.setContentsMargins(pad, pad, pad, pad)
        layout.setSpacing(8)
        rows = table["rows"]
        names = " · ".join(data.METHOD_NAMES.get(r["method"], r["method"]) for r in rows)
        title = QLabel(names)
        title.setObjectName("PanelTitle")
        caption = QLabel(f"{table['folder'].name} · test {table['images']}장 · IoU {data.EVAL_IOU} · 클래스 일치 · "
                         "강조 행: 대시보드가 쓰는 모델")
        caption.setObjectName("Caption")
        caption.setWordWrap(True)
        grid = QTableWidget(len(rows), len(data.COMPARE_COLUMNS))
        grid.setHorizontalHeaderLabels([name for _, name, _ in data.COMPARE_COLUMNS])
        grid.verticalHeader().hide()
        grid.setEditTriggers(QAbstractItemView.NoEditTriggers)
        grid.setSelectionMode(QAbstractItemView.NoSelection)
        grid.setFocusPolicy(Qt.NoFocus)
        grid.setShowGrid(False)
        grid.setWordWrap(False)
        grid.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        grid.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        header = grid.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setDefaultAlignment(Qt.AlignCenter)
        bold = QFont(self.font())
        bold.setBold(True)
        for r, row in enumerate(rows):
            adopted = row["method"] in data.GUI_METHODS
            for c, (key, _, kind) in enumerate(data.COMPARE_COLUMNS):
                text = data.format_value(row.get(key), kind)
                item = QTableWidgetItem(text)
                item.setTextAlignment((Qt.AlignLeft if c == 0 else Qt.AlignRight) | Qt.AlignVCenter)
                if adopted:
                    item.setBackground(QColor(theme.ACCENT_SOFT))
                    item.setFont(bold)
                grid.setItem(r, c, item)
        grid.resizeRowsToContents()
        # 표 높이를 행 수에 맞춘다.
        height = header.sizeHint().height() + sum(grid.rowHeight(r) for r in range(len(rows)))
        grid.setFixedHeight(height + 2 * grid.frameWidth() + 4)
        note = QLabel("임계값: val 150장에서 F1이 가장 높은 신뢰도(RF는 없음) · 일치·오검출·미검출: BBox 수 · "
                      "평균 시간: 영상 한 장 검출 시간(파일 읽기 제외, 장치는 비교 실행 환경)")
        note.setObjectName("Caption")
        note.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(caption)
        layout.addWidget(grid)
        layout.addWidget(note)
        return card
