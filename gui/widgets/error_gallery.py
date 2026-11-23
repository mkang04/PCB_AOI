"""오류 모아보기: 모든 영상의 오검출·종류 오류·미검출을 잘라낸 썸네일 격자 (상단 바 [오류 모음]).

썸네일을 누르면 검사 보기로 돌아가 그 영상의 해당 결함으로 확대한다.
"""

from collections import Counter

from PySide6.QtCore import QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QListView, QListWidget, QListWidgetItem,
                               QVBoxLayout)

from .. import data, theme
from ..worker import THUMB_SIZE, thumb_key
from .image_view import to_qimage
from .motion import AnimatedComboBox

VERDICTS = [("전체 오류", None), ("오검출", "오검출"), ("종류 오류", "종류 오류"), ("미검출", "미검출")]
SPLITS = [("test", "test"), ("val", "val"), ("test + val", None)]
KINDS = [("전체 종류", None)] + [(f"{name} ({data.KIND_KO[name]})", name) for name in data.CLASS_NAMES]
ORDER = {"오검출": 0, "종류 오류": 1, "미검출": 2}


def thumb_icon(thumb, box, kind):
    """썸네일 위에 결과 칸과 같은 규칙으로 BBox를 그린다: 결함 빨간 실선, 미검출 정답 초록 점선."""
    pixmap = QPixmap.fromImage(to_qimage(thumb))
    painter = QPainter(pixmap)
    x1, y1, x2, y2 = box
    rect = QRectF(x1, y1, x2 - x1, y2 - y1)
    if kind == "미검출":
        # 결과 칸과 같게 어두운 테두리 위에 초록 점선을 그려 흰 바탕에서도 보이게 한다.
        pens = [QPen(QColor(theme.BBOX_GT_HALO), theme.BBOX_GT_HALO_WIDTH),
                QPen(QColor(theme.BBOX_GT), theme.BBOX_WIDTH, Qt.DashLine)]
    else:
        pens = [QPen(QColor(theme.BBOX_DEFECT), theme.BBOX_WIDTH)]
    for pen in pens:
        painter.setPen(pen)
        painter.drawRect(rect)
    painter.end()
    return QIcon(pixmap)


def _blank_icon():
    pixmap = QPixmap(THUMB_SIZE, THUMB_SIZE)
    pixmap.fill(QColor(theme.IMAGE_BG))
    return QIcon(pixmap)


class ErrorGallery(QFrame):
    item_chosen = Signal(str, int)   # 영상 ID, 결과 패널 목록의 선택 값

    def __init__(self):
        super().__init__()
        self.setObjectName("GalleryPage")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.items, self.thumbs, self._icons = [], {}, {}
        self.status = ""
        self._blank = _blank_icon()
        title = QLabel("오류 모아보기")
        title.setObjectName("PanelTitle")
        self.split_combo, self.verdict_combo, self.kind_combo = AnimatedComboBox(), AnimatedComboBox(), AnimatedComboBox()
        for combo, options, name in ((self.split_combo, SPLITS, "분할"), (self.verdict_combo, VERDICTS, "판정"),
                                     (self.kind_combo, KINDS, "결함 종류")):
            for text, _ in options:
                combo.addItem(text)
            combo.setAccessibleName(f"오류 모아보기 {name} 필터")
            combo.currentIndexChanged.connect(self.refresh)
        self.caption = QLabel("")
        self.caption.setObjectName("Caption")
        self.caption.setWordWrap(True)
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(title)
        head.addSpacing(12)
        head.addWidget(self.split_combo)
        head.addWidget(self.verdict_combo)
        head.addWidget(self.kind_combo)
        head.addStretch(1)

        self.grid = QListWidget()
        self.grid.setObjectName("Gallery")
        self.grid.setAccessibleName("오류 썸네일 목록. Enter로 해당 영상 열기")
        self.grid.setViewMode(QListView.IconMode)
        self.grid.setIconSize(QSize(THUMB_SIZE, THUMB_SIZE))
        self.grid.setGridSize(QSize(THUMB_SIZE + 28, THUMB_SIZE + 78))
        self.grid.setResizeMode(QListView.Adjust)
        self.grid.setMovement(QListView.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setWordWrap(True)
        self.grid.setSpacing(4)
        self.grid.setSelectionMode(QListWidget.SingleSelection)
        self.grid.itemClicked.connect(self._choose)
        self.grid.itemActivated.connect(self._choose)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(8)
        layout.addLayout(head)
        layout.addWidget(self.caption)
        layout.addWidget(self.grid, 1)

    def set_items(self, items, status):
        """items: worker.collect_errors 결과, status: 캡션 앞에 붙일 상태(임계값·검출 진행)."""
        self.items, self.status = items, status
        self.refresh()

    def set_thumbs(self, thumbs):
        self.thumbs = thumbs
        self.refresh()

    def _selected(self):
        values = (SPLITS[self.split_combo.currentIndex()][1], VERDICTS[self.verdict_combo.currentIndex()][1],
                  KINDS[self.kind_combo.currentIndex()][1])
        split, verdict, kind = values
        return [i for i in self.items
                if (split is None or i["split"] == split) and (verdict is None or i["kind"] == verdict)
                and (kind is None or i["class_name"] == kind)]

    def refresh(self, *_):
        shown = self._selected()
        # 판정 → 종류 → 신뢰도(높은 것부터) → ID 순으로 모은다.
        shown.sort(key=lambda i: (ORDER[i["kind"]], i["class_name"], -(i["score"] or 0), i["id"]))
        counts = Counter(i["kind"] for i in shown)
        detail = " · ".join(f"{k} {counts[k]}" for k in ORDER if counts[k])
        self.caption.setText(f"{self.status} · {len(shown)}개" + (f" ({detail})" if detail else "")
                             + " · 썸네일을 누르면 그 영상의 해당 위치로 이동합니다")
        self.grid.setUpdatesEnabled(False)
        self.grid.clear()
        for item in shown:
            key = thumb_key(item)
            if key not in self._icons and key in self.thumbs:
                self._icons[key] = thumb_icon(*self.thumbs[key], item["kind"])
            score = f" {item['score']:.2f}" if item["score"] is not None else ""
            entry = QListWidgetItem(self._icons.get(key, self._blank), f"{item['id']}\n{item['class_name']}{score}\n{item['kind']}")
            entry.setData(Qt.UserRole, (item["id"], item["key"]))
            entry.setToolTip(f"{item['id']} ({item['split']}) · {data.kind_text(item)} · {item['kind']}"
                             + (f" · 신뢰도 {item['score']:.2f}" if item["score"] is not None else "")
                             + ("\n위치는 정답과 겹치지만 종류가 다릅니다" if item["kind"] == "종류 오류" else ""))
            entry.setTextAlignment(Qt.AlignHCenter | Qt.AlignTop)
            self.grid.addItem(entry)
        self.grid.setUpdatesEnabled(True)

    def missing_thumbs(self):
        return [i for i in self.items if thumb_key(i) not in self.thumbs]

    def _choose(self, entry):
        sample_id, key = entry.data(Qt.UserRole)
        # 확대 전환의 시작 영역: 누른 썸네일 칸(오류 모음 좌표)
        rect = self.grid.visualItemRect(entry)
        self.chosen_rect = QRect(self.grid.viewport().mapTo(self, rect.topLeft()), rect.size())
        self.item_chosen.emit(sample_id, key)
