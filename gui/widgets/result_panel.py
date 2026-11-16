"""오른쪽 결과 패널: 정합 배지, 후보 개수·종류 요약, 후보 목록, 설정값 (1.5, 1.9)."""

from collections import Counter

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from .. import data, theme

# 읽기 전용으로 보여줄 3-3 설정값: (옵션 이름, 표시 이름, 단위)
OPTION_ROWS = [("diff_threshold", "차영상 임계값", ""), ("min_area", "최소 면적", "px"),
               ("open_size", "열림 크기", "px"), ("box_pad", "BBox 여백", "px"),
               ("merge_gap", "병합 간격", "px"), ("nms_iou", "중복 제거 IoU", ""),
               ("border_erode", "가장자리 제외", "px"), ("iou", "평가 IoU", "")]


def set_badge(label, text, state):
    label.setText(text)
    label.setProperty("state", state)
    label.style().unpolish(label)
    label.style().polish(label)


class ResultPanel(QFrame):
    candidate_selected = Signal(object)   # 후보 index 또는 None

    def __init__(self):
        super().__init__()
        self.setObjectName("Panel")
        title = QLabel("결과")
        title.setObjectName("PanelTitle")
        self.source = QLabel("")
        self.source.setObjectName("Caption")
        head = QHBoxLayout()
        head.addWidget(title)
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

        self.count = QLabel("")
        self.count.setObjectName("Count")
        self.summary = QLabel("")
        self.summary.setObjectName("Caption")
        self.summary.setWordWrap(True)
        self.evaluation = QLabel("")
        self.evaluation.setObjectName("Caption")
        self.evaluation.setWordWrap(True)

        self.table = QTableWidget(0, 4)
        self.table.setObjectName("Candidates")
        self.table.setHorizontalHeaderLabels(["번호", "종류", "위치\n(x1,y1,x2,y2)", "면적\n(px)"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setFocusPolicy(Qt.NoFocus)
        header = self.table.horizontalHeader()
        # 번호·위치·면적은 내용 폭, 종류는 남은 폭을 쓴다(최소 창 크기에서만 말줄임).
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.setTextElideMode(Qt.ElideRight)
        self.table.itemSelectionChanged.connect(self._on_select)

        options_title = QLabel("설정값 (읽기 전용)")
        options_title.setObjectName("PanelTitle")
        self.options = QGridLayout()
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
        self.model_caption.setWordWrap(True)

        layout = QVBoxLayout(self)
        pad = theme.PANEL_PADDING_PX
        layout.setContentsMargins(pad, pad, pad, pad)
        layout.setSpacing(8)
        layout.addLayout(head)
        layout.addLayout(badge_row)
        layout.addWidget(self.notice)
        layout.addWidget(self.count)
        layout.addWidget(self.summary)
        layout.addWidget(self.evaluation)
        layout.addWidget(self.table, 1)
        layout.addWidget(options_title)
        layout.addLayout(self.options)
        layout.addWidget(self.model_caption)

    def show_notice(self, text):
        self.notice.setText(text or "")
        self.notice.setVisible(bool(text))

    def show_result(self, result):
        sid = result["id"]
        self.source.setText(f"{sid} · {result.get('source', '')}")
        text, state, note = result["badge"]
        set_badge(self.badge, text, state)
        self.badge_note.setText(note or "")
        candidates = result.get("candidates")
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        if candidates is None:
            self.count.setText("결함 후보 없음")
            reason = result.get("skip_reason")
            self.summary.setText("이 영상은 결함 추출 대상이 아닙니다." + (f" ({reason})" if reason else ""))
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
                self.evaluation.setText("")
            self.table.setRowCount(len(candidates))
            for row, candidate in enumerate(candidates):
                x1, y1, x2, y2 = candidate["bbox"]
                values = [str(candidate["index"] + 1), data.kind_text(candidate),
                          f"{x1},{y1},{x2},{y2}", f"{candidate['area_pixels']:,}"]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setData(Qt.UserRole, candidate["index"])
                    item.setToolTip(value)
                    if col == 0:
                        item.setTextAlignment(Qt.AlignCenter)
                    elif col == 3:
                        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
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
