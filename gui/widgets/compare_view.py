"""모델 비교 보기 (상단 바 [모델 비교]로 4분할 영역과 전환).

맨 위는 대시보드 모델이 속한 재분할(resplit) test 카드, 그 아래는 공식 분할 6-3 비교 결과(참고) 카드다.
두 분할은 시험 조건이 달라 한 표에 섞지 않는다.

읽는 순서가 보이도록 위계를 둔다:
  제목(+ 사용 중 배지) → 핵심 수치 타일(현재 모델만, F1은 보라 큰 글씨) → 기준 한 줄 → 표 → 경고(주황) → 짧은 설명 → 출처(작게)
표는 F1 열을 굵게, 대시보드 모델 행은 accent_soft 바탕·굵게, 그 행(참고 카드는 F1 최고 행)의 F1은 보라로 칠한다.
"""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QScrollArea,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import data, theme

# 핵심 수치 타일: (summary 열, 이름, 형식)
KPI_COLUMNS = [("f1", "F1", "float3"), ("precision", "정밀도", "float3"), ("recall", "재현율", "float3"),
               ("fp", "오검출", "int"), ("fn", "미검출", "int")]
KEY_COLUMN = "f1"   # 표에서 늘 굵게 보여줄 주 지표


def _label(text, name, wrap=False):
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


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

    def show_compare(self, tables, resplit=None):
        self._clear()
        if resplit:
            self.layout_.addWidget(self._card(resplit))
        if not tables and not resplit:
            self.layout_.addWidget(_label("outputs/detector_comparison에 비교 결과(summary.csv)가 없습니다. "
                                          "6-3_compare_detectors.py compare를 먼저 실행하세요.", "Caption", True))
        # 최근 비교를 위에 둔다.
        for table in reversed(tables):
            self.layout_.addWidget(self._card(table))
        self.layout_.addStretch(1)

    def _card(self, table):
        current = table.get("kind") == "current"
        card = QFrame()
        card.setObjectName("CompareCard")
        card.setProperty("current", current)
        layout = QVBoxLayout(card)
        pad = theme.PANEL_PADDING_PX
        layout.setContentsMargins(pad, pad, pad, pad)
        layout.setSpacing(10)

        # 제목 줄: 참고 카드는 회색 제목으로 한 단계 낮춘다.
        head = QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(_label(table["title"], "PanelTitle" if current else "PanelTitleMuted"))
        if table.get("badge"):
            badge = _label(table["badge"], "Badge")
            badge.setProperty("state", "info")
            head.addWidget(badge)
        head.addStretch(1)
        layout.addLayout(head)

        rows = table["rows"]
        kpi_row = next((r for r in rows if r["method"] == table.get("kpi_method")), None)
        if kpi_row is not None:
            layout.addLayout(self._kpis(kpi_row))
        layout.addWidget(_label(table["meta"], "Caption", True))
        layout.addWidget(self._table(rows, table))
        if table.get("warning"):
            layout.addWidget(_label(table["warning"], "Warn", True))
        for note in table.get("notes", []):
            layout.addWidget(_label(f"· {note}", "CompareNote", True))
        if table.get("details"):
            layout.addWidget(_label(f"출처: {table['details']}", "CompareSource", True))
        return card

    def _kpis(self, row):
        # 대시보드 모델의 핵심 수치. F1만 보라 큰 글씨로 두고 나머지는 같은 크기 굵은 글씨.
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        for column, (key, name, kind) in enumerate(KPI_COLUMNS):
            tile = QFrame()
            tile.setObjectName("KpiTile")
            tile.setProperty("accent", key == KEY_COLUMN)
            box = QVBoxLayout(tile)
            box.setContentsMargins(14, 10, 14, 10)
            box.setSpacing(2)
            name_label = _label(name, "KpiName")
            name_label.setProperty("accent", key == KEY_COLUMN)
            box.addWidget(name_label)
            value = _label(data.format_value(row.get(key), kind), "KpiValue")
            value.setProperty("accent", key == KEY_COLUMN)
            box.addWidget(value)
            grid.addWidget(tile, 0, column)
            grid.setColumnStretch(column, 1)
        return grid

    def _table(self, rows, table):
        columns = data.COMPARE_COLUMNS
        grid = QTableWidget(len(rows), len(columns))
        grid.setHorizontalHeaderLabels([name for _, name, _ in columns])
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
        # 보라는 검정보다 옅어 같은 굵기에서도 가늘어 보이므로 강조 칸은 1pt 키운다.
        accent_font = QFont(bold)
        accent_font.setPointSizeF(bold.pointSizeF() + 1)
        # 보라로 칠할 F1 칸: 현재 모델 카드는 대시보드 모델 행, 참고 카드는 F1이 가장 높은 행
        adopted = set(table.get("adopted", ()))
        if adopted:
            accent_rows = {r for r, row in enumerate(rows) if row["method"] in adopted}
        else:
            scores = [float(row.get(KEY_COLUMN) or 0) for row in rows]
            accent_rows = {scores.index(max(scores))} if scores else set()
        for r, row in enumerate(rows):
            highlighted = row["method"] in adopted
            for c, (key, _, kind) in enumerate(columns):
                item = QTableWidgetItem(data.format_value(row.get(key), kind))
                item.setTextAlignment((Qt.AlignLeft if c == 0 else Qt.AlignRight) | Qt.AlignVCenter)
                if highlighted:
                    item.setBackground(QColor(theme.ACCENT_SOFT))
                if highlighted or key == KEY_COLUMN:
                    item.setFont(bold)
                if key == KEY_COLUMN and r in accent_rows:
                    item.setFont(accent_font)
                    item.setForeground(QColor(theme.ACCENT_PURPLE))
                grid.setItem(r, c, item)
        grid.resizeRowsToContents()
        # 표 높이를 행 수에 맞춘다.
        height = header.sizeHint().height() + sum(grid.rowHeight(r) for r in range(len(rows)))
        grid.setFixedHeight(height + 2 * grid.frameWidth() + 4)
        return grid
