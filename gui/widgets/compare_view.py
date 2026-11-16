"""정합 설정 비교 보기: akaze_failure_compare.csv 표 (툴바 [정합 비교]로 4분할 영역과 전환)."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHeaderView, QLabel, QTableWidget, QTableWidgetItem,
                               QVBoxLayout)

from .. import data, theme


class CompareView(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("Panel")
        title = QLabel("정합 설정 비교")
        title.setObjectName("PanelTitle")
        self.caption = QLabel("")
        self.caption.setObjectName("Caption")
        self.caption.setWordWrap(True)
        self.table = QTableWidget(0, len(data.COMPARE_COLUMNS))
        self.table.setHorizontalHeaderLabels([name for _, name, _ in data.COMPARE_COLUMNS])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setDefaultAlignment(Qt.AlignCenter)
        self.note = QLabel("양호: 정합 양호 판정 · 3px/10px: 격자 정답 대비 정합 오차 · "
                           "실패→양호, 새로 좋아짐/나빠짐, 순이득: 기준 설정(baseline) 대비 영상 수 (CSV 값 그대로)")
        self.note.setObjectName("Caption")
        self.note.setWordWrap(True)
        layout = QVBoxLayout(self)
        pad = theme.PANEL_PADDING_PX
        layout.setContentsMargins(pad, pad, pad, pad)
        layout.setSpacing(8)
        layout.addWidget(title)
        layout.addWidget(self.caption)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.note)

    def show_compare(self, compare):
        self.table.setRowCount(0)
        if not compare:
            self.caption.setText("akaze_failure_compare.csv를 찾지 못했습니다.")
            return
        rows, adopted = compare["rows"], compare["adopted"]
        total = rows[0].get("total", "-") if rows else "-"
        adopted_name = rows[adopted]["setting"] if adopted is not None else "확인 불가"
        self.caption.setText(f"{compare['path'].name} · 설정 {len(rows)}개 · 영상 {total}장씩 비교 · "
                             f"채택 설정: {adopted_name} (best.json 기준, 강조 행)")
        self.table.setRowCount(len(rows))
        bold = QFont(self.font())
        bold.setBold(True)
        for r, row in enumerate(rows):
            for c, (key, _, kind) in enumerate(data.COMPARE_COLUMNS):
                text = data.format_value(row.get(key), kind)
                if key == "setting" and r == adopted:
                    text += "  (채택)"
                item = QTableWidgetItem(text)
                item.setTextAlignment((Qt.AlignLeft if c == 0 else Qt.AlignRight) | Qt.AlignVCenter)
                if r == adopted:
                    item.setBackground(QColor(theme.ACCENT_SOFT))
                    item.setFont(bold)
                self.table.setItem(r, c, item)
        self.table.resizeRowsToContents()
