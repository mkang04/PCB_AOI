"""4분할의 이미지 칸 하나 (pcb-aoi-gui-design 1.6, 2.4)."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from .. import theme


def to_qimage(array):
    # numpy 영상 → QImage (메인 스레드에서만 호출)
    if array is None:
        return None
    array = np.ascontiguousarray(array)
    height, width = array.shape[:2]
    if array.ndim == 2:
        return QImage(array.data, width, height, width, QImage.Format_Grayscale8).copy()
    rgb = np.ascontiguousarray(array[..., ::-1])
    return QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy()


def paint_boxes(painter, origin, scale, bounds, candidates, gt, selected, show_gt):
    """결과 칸의 BBox·이름표를 그린다. origin·scale은 이미지 좌표 → 화면 좌표 변환 값이다."""

    def to_rect(box):
        x1, y1, x2, y2 = box[:4]
        return QRectF(origin.x() + x1 * scale, origin.y() + y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale)

    painter.save()
    painter.setRenderHint(QPainter.Antialiasing, False)
    if show_gt:
        pen = QPen(QColor(theme.BBOX_GT), theme.BBOX_WIDTH, Qt.DashLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        for box in gt:
            painter.drawRect(to_rect(box))

    red = QColor(theme.BBOX_DEFECT)
    fill = QColor(red)
    fill.setAlphaF(theme.BBOX_SELECTED_FILL_ALPHA)
    font = QFont(painter.font())
    font.setPointSize(theme.BBOX_LABEL_PT)
    font.setBold(True)
    metrics = QFontMetricsF(font)
    # 선택한 후보는 다른 후보에 가리지 않도록 마지막에 그린다.
    order = sorted(candidates, key=lambda c: c.get("index") == selected)
    for candidate in order:
        is_selected = candidate.get("index") == selected
        rect = to_rect(candidate["bbox"])
        pen = QPen(red, theme.BBOX_SELECTED_WIDTH if is_selected else theme.BBOX_WIDTH)
        pen.setCosmetic(True)
        pen.setJoinStyle(Qt.MiterJoin)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill) if is_selected else Qt.NoBrush)
        painter.drawRect(rect)
        name = candidate.get("class_name")
        if not name:
            continue
        # 이름표: BBox 왼쪽 위 바깥, 위쪽 공간이 없으면 BBox 안쪽 위
        width, height = metrics.horizontalAdvance(name) + 8, metrics.height() + 2
        top = rect.top() - height if rect.top() - height >= bounds.top() else rect.top()
        left = min(rect.left(), bounds.right() - width)
        tag = QRectF(left, top, width, height)
        painter.setPen(Qt.NoPen)
        painter.setBrush(red)
        painter.drawRect(tag)
        painter.setFont(font)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(tag, Qt.AlignCenter, name)
    painter.restore()


class ImageCanvas(QWidget):
    candidate_clicked = Signal(int)

    def __init__(self, draw_boxes=False):
        super().__init__()
        self.draw_boxes = draw_boxes
        self.image = None
        self._scaled = None
        self.candidates, self.gt, self.selected, self.show_gt = [], [], None, False
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(QSize(80, 60))

    def set_image(self, image):
        self.image = QPixmap.fromImage(image) if image is not None else None
        self._scaled = None
        self.update()

    def set_overlay(self, candidates=None, gt=None, selected=None, show_gt=None):
        if candidates is not None:
            self.candidates = candidates
        if gt is not None:
            self.gt = gt
        if show_gt is not None:
            self.show_gt = show_gt
        self.selected = selected
        self.update()

    def _placement(self):
        # 원본 비율을 유지한 채 칸에 들어가는 가장 큰 크기로 가운데에 둔다.
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        x, y = (self.width() - size.width()) / 2, (self.height() - size.height()) / 2
        return QRectF(x, y, size.width(), size.height()), size.width() / self.image.width()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.IMAGE_BG))
        if self.image is None:
            painter.setPen(QColor(theme.TEXT_SUB))
            painter.drawText(self.rect(), Qt.AlignCenter, "이미지 없음")
            return
        target, scale = self._placement()
        if self._scaled is None or self._scaled.size() != target.size().toSize():
            self._scaled = self.image.scaled(target.size().toSize(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        painter.drawPixmap(target.topLeft(), self._scaled)
        if self.draw_boxes:
            paint_boxes(painter, target.topLeft(), scale, target, self.candidates, self.gt,
                        self.selected, self.show_gt)

    def mousePressEvent(self, event):
        if not (self.draw_boxes and self.image is not None and self.candidates):
            return
        target, scale = self._placement()
        point = (event.position() - target.topLeft()) / scale
        hits = [c for c in self.candidates
                if c["bbox"][0] <= point.x() < c["bbox"][2] and c["bbox"][1] <= point.y() < c["bbox"][3]]
        if hits:
            # 겹치면 가장 작은 BBox를 고른다.
            best = min(hits, key=lambda c: (c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]))
            self.candidate_clicked.emit(best["index"])


class ImageView(QFrame):
    """칸 제목(12pt 굵게) + 이미지 캔버스."""

    def __init__(self, title, draw_boxes=False):
        super().__init__()
        self.setObjectName("ImageCell")
        self.title = QLabel(title)
        self.title.setObjectName("CellTitle")
        self.caption = QLabel("")
        self.caption.setObjectName("Caption")
        self.canvas = ImageCanvas(draw_boxes)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(self.title)
        head.addStretch(1)
        head.addWidget(self.caption)
        layout = QVBoxLayout(self)
        pad = theme.PANEL_PADDING_PX
        layout.setContentsMargins(pad, pad - 4, pad, pad)
        layout.setSpacing(6)
        layout.addLayout(head)
        layout.addWidget(self.canvas, 1)

    def set_array(self, array, caption=""):
        self.canvas.set_image(to_qimage(array))
        self.caption.setText(caption or "")


def render_result(array, candidates, gt, show_gt):
    """결과 칸과 같은 방식으로 원본 크기 결과 영상을 만든다([저장]용)."""
    image = to_qimage(array).convertToFormat(QImage.Format_RGB32)
    painter = QPainter(image)
    bounds = QRectF(0, 0, image.width(), image.height())
    paint_boxes(painter, QPointF(0, 0), 1.0, bounds, candidates, gt, None, show_gt)
    painter.end()
    return image
