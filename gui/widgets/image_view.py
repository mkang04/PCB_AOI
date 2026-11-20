"""4분할의 이미지 칸 하나와 네 칸이 함께 쓰는 확대 상태 (pcb-aoi-gui-design 1.6, 2.4)."""

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from .. import theme

ZOOM_CONTEXT = 3.0      # 후보 확대 시 BBox 크기 대비 보여줄 범위
ZOOM_FOCUS_MIN = 128.0  # 후보 확대 시 보이는 영역의 최소 짧은 변(px), 주변 배선이 함께 보이게 한다
ZOOM_MIN_VIEW = 24.0    # 휠로 가장 많이 확대했을 때 보이는 영역의 짧은 변(px)
WHEEL_STEP = 1.25       # 휠 한 칸당 확대 배율
DRAG_THRESHOLD = 4      # 이 거리(px) 이상 움직이면 클릭이 아니라 이동으로 본다
MINIMAP_SIZE = 120      # 확대 중 결과 칸 오른쪽 아래 미니맵의 긴 변(px)
MINIMAP_MARGIN = 8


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


class ZoomState(QObject):
    """네 칸이 같은 영역을 보도록 공유하는 확대 상태. view가 None이면 전체 보기."""

    changed = Signal()
    hover_changed = Signal()

    def __init__(self):
        super().__init__()
        self.view = None
        self.image_size = None
        # 마우스가 가리키는 영상 좌표와 그 칸. 다른 칸들이 같은 좌표에 십자 표시를 그린다.
        self.hover = None
        self.hover_source = None

    def set_hover(self, point, source):
        if point is None and self.hover is None:
            return
        self.hover = point
        self.hover_source = source if point is not None else None
        self.hover_changed.emit()

    def set_image_size(self, width, height):
        if self.image_size != (width, height):
            self.image_size = (width, height)
            self.reset()

    def reset(self):
        if self.view is not None:
            self.view = None
            self.changed.emit()

    def _clamp(self, rect):
        width, height = self.image_size
        x = min(max(rect.x(), 0), width - rect.width()) if rect.width() <= width else (width - rect.width()) / 2
        y = min(max(rect.y(), 0), height - rect.height()) if rect.height() <= height else (height - rect.height()) / 2
        return QRectF(x, y, rect.width(), rect.height())

    def _set(self, rect):
        width, height = self.image_size
        # 영상 전체가 들어가면 전체 보기로 돌아간다.
        self.view = None if rect.width() >= width and rect.height() >= height else self._clamp(rect)
        self.changed.emit()

    def focus_box(self, box, aspect):
        # 선택한 후보 주변을 칸 비율에 맞춰 확대한다.
        if not self.image_size:
            return
        x1, y1, x2, y2 = box[:4]
        width = max((x2 - x1) * ZOOM_CONTEXT, ZOOM_FOCUS_MIN)
        height = max((y2 - y1) * ZOOM_CONTEXT, ZOOM_FOCUS_MIN)
        if width / height < aspect:
            width = height * aspect
        else:
            height = width / aspect
        center = QPointF((x1 + x2) / 2, (y1 + y2) / 2)
        self._set(QRectF(center.x() - width / 2, center.y() - height / 2, width, height))

    def zoom_at(self, point, factor, aspect):
        # point(영상 좌표)를 고정한 채 확대·축소한다.
        if not self.image_size:
            return
        width, height = self.image_size
        current = self.view
        if current is None:
            # 전체 보기 영역을 칸 비율로 넓힌 사각형에서 시작한다.
            w, h = (height * aspect, height) if width / height < aspect else (width, width / aspect)
            current = QRectF((width - w) / 2, (height - h) / 2, w, h)
        new_w = current.width() / factor
        new_h = current.height() / factor
        if min(new_w, new_h) < ZOOM_MIN_VIEW:
            scale = ZOOM_MIN_VIEW / min(new_w, new_h)
            new_w, new_h = new_w * scale, new_h * scale
        left = point.x() - (point.x() - current.x()) * new_w / current.width()
        top = point.y() - (point.y() - current.y()) * new_h / current.height()
        self._set(QRectF(left, top, new_w, new_h))

    def pan(self, dx, dy):
        if self.view is not None:
            self.view = self._clamp(self.view.translated(dx, dy))
            self.changed.emit()

    def pan_fraction(self, fx, fy):
        # 키보드 이동: 보이는 영역 크기의 비율만큼 옮긴다.
        if self.view is not None:
            self.pan(self.view.width() * fx, self.view.height() * fy)

    def zoom_center(self, factor, aspect):
        # 키보드 확대·축소: 보이는 영역의 가운데를 기준으로 한다.
        if not self.image_size:
            return
        width, height = self.image_size
        center = self.view.center() if self.view is not None else QPointF(width / 2, height / 2)
        self.zoom_at(center, factor, aspect)

    def center_on(self, point):
        # 미니맵 클릭: 보이는 영역의 가운데를 point로 옮긴다.
        if self.view is not None:
            rect = QRectF(self.view)
            rect.moveCenter(point)
            self.view = self._clamp(rect)
            self.changed.emit()


def _place_tag(rect, size, bounds, taken):
    # 이름표 위치 후보: BBox 왼쪽 위 바깥 → 왼쪽 아래 바깥 → 안쪽 위. 다른 이름표와 겹치지 않는 첫 자리를 쓴다.
    width, height = size
    left = min(max(rect.left(), bounds.left()), bounds.right() - width)
    spots = [QRectF(left, rect.top() - height, width, height),
             QRectF(left, rect.bottom(), width, height),
             QRectF(left, rect.top(), width, height)]
    inside = [s for s in spots if bounds.contains(s)] or [spots[2]]
    for spot in inside:
        if not any(spot.intersects(t) for t in taken):
            return spot
    return inside[0]


def paint_boxes(painter, origin, scale, bounds, candidates, gt, selected, show_gt, missed=(), low=(), labels=True):
    """BBox·이름표를 그린다. origin·scale은 영상 좌표 → 화면 좌표 변환 값이다.

    candidates: 최종 결함(빨간 실선), low: 임계값 미만 후보(주황 점선, 이름표 없음), labels: 최종 결함 이름표 여부
    """

    def to_rect(box):
        x1, y1, x2, y2 = box[:4]
        return QRectF(origin.x() + x1 * scale, origin.y() + y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale)

    painter.save()
    painter.setClipRect(bounds)
    painter.setRenderHint(QPainter.Antialiasing, False)
    font = QFont(painter.font())
    font.setPointSize(theme.BBOX_LABEL_PT)
    font.setBold(True)
    metrics = QFontMetricsF(font)
    tags = []   # (영역, 글자, 바탕색)

    def tag(rect, text, color):
        # 확대로 BBox가 보이는 영역 밖에 있으면 이름표도 그리지 않는다(가장자리에 붙어 보이지 않게).
        if not rect.intersects(bounds):
            return
        size = (metrics.horizontalAdvance(text) + 8, metrics.height() + 2)
        spot = _place_tag(rect, size, bounds, [t[0] for t in tags])
        tags.append((spot, text, color))

    # 정답: [정답 표시]를 켜면 전부, 끄더라도 미검출 정답은 항상 그린다.
    # 결함 BBox와 같은 자리에 겹쳐 가리지 않도록 화면 기준 BBOX_GT_OFFSET px 바깥으로 넓혀 그린다.
    offset = theme.BBOX_GT_OFFSET

    def gt_rect(box):
        return to_rect(box).adjusted(-offset, -offset, offset, offset)

    missed_keys = {tuple(box[:4]) for box in missed}
    gt_rects = [gt_rect(box) for box in gt if show_gt or tuple(box[:4]) in missed_keys]
    # 미검출 이름표는 결함 이름표보다 먼저 자리를 잡는다(기존 순서 유지).
    for box in missed:
        tag(gt_rect(box), "미검출", QColor(theme.BBOX_GT_LABEL_BG))

    # 임계값 미만 후보: 최종 결함 아래에 가는 주황 점선으로 그린다.
    low_pen = QPen(QColor(theme.BBOX_LOW), 1, Qt.DashLine)
    low_pen.setCosmetic(True)
    painter.setPen(low_pen)
    for candidate in low:
        painter.drawRect(to_rect(candidate["bbox"]))

    red = QColor(theme.BBOX_DEFECT)
    fill = QColor(red)
    fill.setAlphaF(theme.BBOX_SELECTED_FILL_ALPHA)
    # 선택한 후보는 다른 후보에 가리지 않도록 마지막에 그린다.
    for candidate in sorted(candidates, key=lambda c: c.get("index") == selected):
        is_selected = candidate.get("index") == selected
        rect = to_rect(candidate["bbox"])
        pen = QPen(red, theme.BBOX_SELECTED_WIDTH if is_selected else theme.BBOX_WIDTH)
        pen.setCosmetic(True)
        pen.setJoinStyle(Qt.MiterJoin)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill) if is_selected else Qt.NoBrush)
        painter.drawRect(rect)
        if labels:
            name = candidate.get("class_name")
            number = candidate.get("index", 0) + 1
            # 정답을 함께 그리면 이름표가 정답 선을 덮지 않게 그만큼 바깥에 붙인다.
            spot = rect.adjusted(-offset, -offset, offset, offset) if gt_rects else rect
            tag(spot, f"{number} {name}" if name else str(number), red)

    # 정답은 결함 BBox보다 나중에 그려 가려지지 않게 한다.
    # 어두운 실선 테두리 위에 초록 점선을 얹어 흰 바탕에서도 점선이 보이게 한다.
    halo_pen = QPen(QColor(theme.BBOX_GT_HALO), theme.BBOX_GT_HALO_WIDTH)
    gt_pen = QPen(QColor(theme.BBOX_GT), theme.BBOX_WIDTH, Qt.DashLine)
    for pen in (halo_pen, gt_pen):
        pen.setCosmetic(True)
        pen.setJoinStyle(Qt.MiterJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        for rect in gt_rects:
            painter.drawRect(rect)

    painter.setFont(font)
    for spot, text, color in tags:
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawRect(spot)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(spot, Qt.AlignCenter, text)
    painter.restore()


class ImageCanvas(QWidget):
    candidate_clicked = Signal(int)

    def __init__(self, zoom, draw_boxes=None):
        super().__init__()
        self.zoom = zoom
        # draw_boxes: None(영상만), "all"(전체 후보, 이름표 없음), "result"(최종 결과, 이름표·정답·미니맵·클릭)
        self.draw_boxes = draw_boxes
        self.image = None
        self.empty_text = "이미지 없음"
        self._scaled = None
        self._minimap = None
        self._press = None
        self.loading = False
        self.candidates, self.gt, self.missed, self.selected, self.show_gt = [], [], [], None, False
        self.low = []
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(QSize(80, 60))
        # 버튼을 누르지 않아도 마우스 이동을 받아 다른 칸에 위치를 알린다.
        self.setMouseTracking(True)
        zoom.changed.connect(self._on_zoom)
        zoom.hover_changed.connect(self.update)

    def set_image(self, image, empty_text="이미지 없음"):
        self.image = QPixmap.fromImage(image) if image is not None else None
        self.empty_text = empty_text
        self._scaled = None
        self._minimap = None
        self._on_zoom()

    def _minimap_rect(self):
        # 확대 중인 결과 칸에만 미니맵을 둔다.
        if not (self.draw_boxes == "result" and self.image is not None and self.zoom.view is not None):
            return None
        size = self.image.size().scaled(MINIMAP_SIZE, MINIMAP_SIZE, Qt.KeepAspectRatio)
        w, h, m = size.width(), size.height(), MINIMAP_MARGIN
        # 오른쪽 아래 → 왼쪽 아래 → 오른쪽 위 → 왼쪽 위 중 후보·정답 BBox를 가리지 않는 첫 모서리
        corners = [QRectF(self.width() - w - m, self.height() - h - m, w, h), QRectF(m, self.height() - h - m, w, h),
                   QRectF(self.width() - w - m, m, w, h), QRectF(m, m, w, h)]
        origin, scale, _ = self._placement()
        boxes = [QRectF(origin.x() + b[0] * scale, origin.y() + b[1] * scale,
                        (b[2] - b[0]) * scale, (b[3] - b[1]) * scale)
                 for b in [c["bbox"] for c in self.candidates] + [g[:4] for g in self.missed]]
        for corner in corners:
            if not any(corner.adjusted(-24, -24, 24, 24).intersects(box) for box in boxes):
                return corner
        return corners[0]

    def _paint_minimap(self, painter, rect):
        if self._minimap is None or self._minimap.size() != rect.size().toSize():
            self._minimap = self.image.scaled(rect.size().toSize(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.drawPixmap(rect.topLeft(), self._minimap)
        painter.setPen(QPen(QColor(theme.BORDER), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)
        # 현재 보이는 영역: 진한 회색 실선 + 흰 외곽선 (분홍·보라는 이미지 위에 쓰지 않는다)
        scale = rect.width() / self.image.width()
        view = self.zoom.view
        shown = QRectF(rect.x() + view.x() * scale, rect.y() + view.y() * scale,
                       view.width() * scale, view.height() * scale).intersected(rect)
        painter.setPen(QPen(QColor("#FFFFFF"), 4))
        painter.drawRect(shown)
        painter.setPen(QPen(QColor(theme.TEXT), 2))
        painter.drawRect(shown)
        painter.restore()

    def set_overlay(self, candidates=None, gt=None, selected=None, show_gt=None, missed=None, low=None):
        if candidates is not None:
            self.candidates = candidates
        if low is not None:
            self.low = low
        if gt is not None:
            self.gt = gt
        if missed is not None:
            self.missed = missed
        if show_gt is not None:
            self.show_gt = show_gt
        self.selected = selected
        self.update()

    def aspect(self):
        return self.width() / max(1, self.height())

    def _on_zoom(self):
        self.setCursor(Qt.OpenHandCursor if self.zoom.view is not None and self.image is not None else Qt.ArrowCursor)
        self.update()

    def _view(self):
        if self.zoom.view is not None:
            return self.zoom.view
        return QRectF(0, 0, self.image.width(), self.image.height())

    def _placement(self):
        # 보이는 영역(view)이 칸에 들어가는 가장 큰 배율로, 원본 비율을 유지해 가운데에 둔다.
        view = self._view()
        scale = min(self.width() / view.width(), self.height() / view.height())
        offset = QPointF((self.width() - view.width() * scale) / 2, (self.height() - view.height() * scale) / 2)
        origin = offset - view.topLeft() * scale
        shown = QRectF(origin, QPointF(origin.x() + self.image.width() * scale,
                                       origin.y() + self.image.height() * scale)).intersected(QRectF(self.rect()))
        return origin, scale, shown

    def zoom_factor(self):
        if self.image is None or self.zoom.view is None:
            return 1.0
        full = min(self.width() / self.image.width(), self.height() / self.image.height())
        return self._placement()[1] / full

    def set_loading(self, loading):
        if self.loading != loading:
            self.loading = loading
            self.update()

    def _paint_loading(self, painter):
        # 다른 영상을 불러오는 동안 이전 영상을 흐리게 덮고 안내를 쓴다.
        if not self.loading:
            return
        veil = QColor(theme.WORKBENCH_BG)
        veil.setAlphaF(0.72)
        painter.fillRect(self.rect(), veil)
        painter.setPen(QColor(theme.WORKBENCH_TEXT))
        painter.drawText(self.rect(), Qt.AlignCenter, "불러오는 중…")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.WORKBENCH_BG))
        if self.image is None:
            if not self.loading:
                painter.setPen(QColor(theme.WORKBENCH_TEXT_SUB))
                painter.drawText(self.rect(), Qt.AlignCenter, self.empty_text)
            self._paint_loading(painter)
            return
        origin, scale, shown = self._placement()
        if self.zoom.view is None:
            if self._scaled is None or self._scaled.size() != shown.size().toSize():
                self._scaled = self.image.scaled(shown.size().toSize(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            painter.drawPixmap(shown.topLeft(), self._scaled)
        else:
            # 2배 이상 확대하면 픽셀 경계가 보이도록 최근접 보간을 쓴다(결함 모양 확인용).
            painter.setRenderHint(QPainter.SmoothPixmapTransform, scale < 2)
            source = QRectF((shown.topLeft() - origin) / scale, shown.size() / scale)
            painter.drawPixmap(shown, self.image, source)
        if self.draw_boxes == "result":
            paint_boxes(painter, origin, scale, shown, self.candidates, self.gt,
                        self.selected, self.show_gt, self.missed)
        elif self.draw_boxes == "all":
            paint_boxes(painter, origin, scale, shown, self.candidates, [], None, False, low=self.low, labels=False)
        self._paint_cursor_mark(painter, origin, scale, shown)
        minimap = self._minimap_rect()
        if minimap is not None:
            self._paint_minimap(painter, minimap)
        self._paint_loading(painter)

    def _paint_cursor_mark(self, painter, origin, scale, shown):
        # 마우스가 가리키는 영상 좌표에 얇은 기준선(동서남북, 영상 끝까지)과 굵은 십자를 그린다.
        # 기준선은 네 칸 모두, 굵은 십자는 마우스가 없는 칸에만 그린다(마우스 칸은 실제 커서가 있다).
        point = self.zoom.hover
        if point is None:
            return
        center = origin + point * scale
        if not shown.contains(center):
            return
        gap, arm = theme.CURSOR_MARK_GAP, theme.CURSOR_MARK_GAP + theme.CURSOR_MARK_ARM
        x, y = center.x(), center.y()

        def cross(inner, outer_x0, outer_x1, outer_y0, outer_y1):
            # 가운데 inner 반지름을 비운 동서남북 네 선분
            return [(QPointF(outer_x0, y), QPointF(x - inner, y)), (QPointF(x + inner, y), QPointF(outer_x1, y)),
                    (QPointF(x, outer_y0), QPointF(x, y - inner)), (QPointF(x, y + inner), QPointF(x, outer_y1))]

        painter.save()
        painter.setClipRect(shown)
        painter.setRenderHint(QPainter.Antialiasing, False)
        # 기준선: 1px, 흰 실선 위에 진한 회색 점선을 얹어 흰·검 번갈이로 어느 바탕에서도 보이게 한다.
        guides = cross(arm, shown.left(), shown.right(), shown.top(), shown.bottom())
        dash = QPen(QColor(theme.CURSOR_MARK), 1)
        dash.setDashPattern([theme.CURSOR_GUIDE_DASH, theme.CURSOR_GUIDE_DASH])
        for pen in (QPen(QColor(theme.CURSOR_MARK_OUTLINE), 1), dash):
            painter.setPen(pen)
            for start, end in guides:
                painter.drawLine(start, end)
        if self.zoom.hover_source is not self:
            # 포인터: 굵은 진한 회색 십자 + 흰 외곽선
            marks = cross(gap, x - arm, x + arm, y - arm, y + arm)
            for color, width in ((theme.CURSOR_MARK_OUTLINE, theme.CURSOR_MARK_WIDTH + 2),
                                 (theme.CURSOR_MARK, theme.CURSOR_MARK_WIDTH)):
                pen = QPen(QColor(color), width)
                pen.setCapStyle(Qt.SquareCap)
                painter.setPen(pen)
                for start, end in marks:
                    painter.drawLine(start, end)
        painter.restore()

    def _to_image(self, pos):
        origin, scale, _ = self._placement()
        return (pos - origin) / scale

    def _update_hover(self, pos):
        # 영상 안이면 그 좌표를, 영상 밖(작업대 여백)이면 없음을 다른 칸에 알린다.
        if self.image is None:
            self.zoom.set_hover(None, None)
            return
        point = self._to_image(pos)
        inside = 0 <= point.x() < self.image.width() and 0 <= point.y() < self.image.height()
        # 미니맵 위는 큰 영상의 그 자리를 가리키는 것이 아니므로 표시하지 않는다.
        minimap = self._minimap_rect()
        inside = inside and not (minimap is not None and minimap.contains(pos))
        self.zoom.set_hover(point if inside else None, self)

    def leaveEvent(self, event):
        self.zoom.set_hover(None, None)
        super().leaveEvent(event)

    def wheelEvent(self, event):
        if self.image is None:
            return
        steps = event.angleDelta().y() / 120
        if steps:
            self.zoom.zoom_at(self._to_image(event.position()), WHEEL_STEP ** steps, self.aspect())

    def mousePressEvent(self, event):
        minimap = self._minimap_rect()
        if event.button() == Qt.LeftButton and minimap is not None and minimap.contains(event.position()):
            # 미니맵을 누르면 그 위치로 이동한다.
            scale = minimap.width() / self.image.width()
            self.zoom.center_on((event.position() - minimap.topLeft()) / scale)
            self._press = None
            return
        if event.button() == Qt.LeftButton:
            self._press = (event.position(), event.position(), False)
            if self.zoom.view is not None:
                self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        self._update_hover(event.position())
        if self._press is None or self.image is None:
            return
        start, last, dragging = self._press
        if not dragging and (event.position() - start).manhattanLength() < DRAG_THRESHOLD:
            return
        if self.zoom.view is not None:
            scale = self._placement()[1]
            delta = (last - event.position()) / scale
            self.zoom.pan(delta.x(), delta.y())
        self._press = (start, event.position(), True)

    def mouseReleaseEvent(self, event):
        press, self._press = self._press, None
        self._on_zoom()
        if press is None or press[2] or not (self.draw_boxes == "result" and self.image is not None and self.candidates):
            return
        point = self._to_image(event.position())
        hits = [c for c in self.candidates
                if c["bbox"][0] <= point.x() < c["bbox"][2] and c["bbox"][1] <= point.y() < c["bbox"][3]]
        if hits:
            # 겹치면 가장 작은 BBox를 고른다.
            best = min(hits, key=lambda c: (c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]))
            self.candidate_clicked.emit(best["index"])

    def mouseDoubleClickEvent(self, event):
        self.zoom.reset()


# 범례 항목: (글자, 종류, 색, 선 모양). 종류 box는 사각형 기호, tag는 이름표 기호
RESULT_LEGEND = [("결함", "box", theme.BBOX_DEFECT, Qt.SolidLine), ("정답", "box", theme.BBOX_GT, Qt.DashLine),
                 ("미검출", "tag", theme.BBOX_GT_LABEL_BG, None)]
ALL_LEGEND = [("임계값 이상", "box", theme.BBOX_DEFECT, Qt.SolidLine), ("미만", "box", theme.BBOX_LOW, Qt.DashLine)]
# 겹쳐 보기 범례: fill은 칠한 사각형 기호
OVERLAY_LEGEND = [("기준에만", "fill", theme.OVERLAY_TEMP_ONLY, None), ("검사에만", "fill", theme.OVERLAY_TEST_ONLY, None)]


class Legend(QWidget):
    """칸 제목 줄 범례. 기호는 칸에 그린 것과 같은 색·선으로 직접 그린다."""

    def __init__(self, items):
        super().__init__()
        self.items = items
        self.font_ = QFont(self.font())
        self.font_.setPointSize(theme.FONT_CAPTION_PT)
        metrics = QFontMetricsF(self.font_)
        width = sum((18 + metrics.horizontalAdvance(t) + 12) if kind in ("box", "fill") else (metrics.horizontalAdvance(t) + 20)
                    for t, kind, _, _ in items)
        self.setFixedSize(int(width), int(metrics.height()) + 4)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setFont(self.font_)
        metrics = QFontMetricsF(self.font_)
        middle = self.height() / 2
        x = 0.0
        for text, kind, color, style in self.items:
            if kind in ("box", "fill"):
                if kind == "box":
                    painter.setPen(QPen(QColor(color), 2, style))
                    painter.setBrush(Qt.NoBrush)
                else:
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QColor(color))
                painter.drawRect(QRectF(x + 1, middle - 6, 12, 12))
                painter.setPen(QColor(theme.WORKBENCH_TEXT_SUB))
                painter.drawText(QRectF(x + 18, 0, metrics.horizontalAdvance(text) + 2, self.height()),
                                 Qt.AlignVCenter, text)
                x += 18 + metrics.horizontalAdvance(text) + 12
            else:
                tag = QRectF(x, middle - metrics.height() / 2, metrics.horizontalAdvance(text) + 8, metrics.height())
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(color))
                painter.drawRect(tag)
                painter.setPen(QColor("#FFFFFF"))
                painter.drawText(tag, Qt.AlignCenter, text)
                x += metrics.horizontalAdvance(text) + 20


class ImageView(QFrame):
    """칸 제목(굵게) + 이미지 캔버스. 결과·전체 후보 칸은 범례를 함께 둔다."""

    def __init__(self, title, zoom, draw_boxes=None, legend=None, legend_name=""):
        super().__init__()
        self.setObjectName("ImageCell")
        self.title = QLabel(title)
        self.title.setObjectName("CellTitle")
        self.caption = QLabel("")
        self.caption.setObjectName("CellCaption")
        # 칸 설명은 좁으면 잘려도 되므로 칸 최소 폭을 키우지 않게 한다(네 칸 크기를 같게 유지).
        self.caption.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.caption.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.canvas = ImageCanvas(zoom, draw_boxes)
        # 스크린 리더가 칸 이름을 읽도록 한다.
        self.canvas.setAccessibleName(f"{title} 영상")
        head = QHBoxLayout()
        self.head = head
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(16)
        # 제목 | 설명(남는 폭을 차지, 오른쪽 정렬, 좁으면 잘림) | 범례 | 칸 전용 조작
        head.addWidget(self.title)
        head.addWidget(self.caption, 1)
        if legend:
            widget = Legend(legend)
            widget.setAccessibleName(legend_name)
            head.addWidget(widget)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)
        layout.addLayout(head)
        layout.addWidget(self.canvas, 1)

    def add_control(self, widget):
        # 칸 제목 줄 오른쪽 끝에 이 칸 전용 조작 위젯을 둔다.
        self.head.addWidget(widget)

    def set_title(self, text):
        self.title.setText(text)

    def set_array(self, array, caption="", empty_text="이미지 없음"):
        self.canvas.set_image(to_qimage(array), empty_text)
        self.caption.setText(caption or "")


def render_result(array, candidates, gt, show_gt, missed=()):
    """결과 칸과 같은 방식으로 원본 크기 결과 영상을 만든다([저장]용)."""
    image = to_qimage(array).convertToFormat(QImage.Format_RGB32)
    painter = QPainter(image)
    bounds = QRectF(0, 0, image.width(), image.height())
    paint_boxes(painter, QPointF(0, 0), 1.0, bounds, candidates, gt, None, show_gt, missed)
    painter.end()
    return image
