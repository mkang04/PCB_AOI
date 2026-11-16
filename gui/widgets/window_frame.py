"""테두리 없는 창의 바깥 그림자와 가장자리 크기 조절 (pcb-aoi-gui-design 2.0 창 틀).

창 배경을 투명하게 두고 내용 둘레에 여백을 남겨 그 여백에만 그림자를 직접 그린다.
QGraphicsDropShadowEffect를 창 전체에 걸면 이미지 칸을 다시 그릴 때마다 화면 전체를 흐리게 다시 계산해 느려진다.
여백을 누르고 끌면 그 변·모서리 방향으로 창 크기를 바꾼다(운영체제 크기 조절 사용).
"""

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QVBoxLayout, QWidget

from .. import theme

_CURSORS = {
    Qt.LeftEdge: Qt.SizeHorCursor, Qt.RightEdge: Qt.SizeHorCursor,
    Qt.TopEdge: Qt.SizeVerCursor, Qt.BottomEdge: Qt.SizeVerCursor,
    Qt.LeftEdge | Qt.TopEdge: Qt.SizeFDiagCursor, Qt.RightEdge | Qt.BottomEdge: Qt.SizeFDiagCursor,
    Qt.RightEdge | Qt.TopEdge: Qt.SizeBDiagCursor, Qt.LeftEdge | Qt.BottomEdge: Qt.SizeBDiagCursor,
}


class ShadowFrame(QWidget):
    """content 둘레에 그림자 여백을 두는 중앙 위젯. 최대화하면 여백과 그림자를 없앤다."""

    def __init__(self, content):
        super().__init__()
        self.content = content
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setSpacing(0)
        self.layout_.addWidget(content)
        self.set_shadow(True)

    @property
    def margin(self):
        return self.layout_.contentsMargins().left()

    def set_shadow(self, enabled):
        m = theme.WINDOW_SHADOW_MARGIN if enabled else 0
        self.layout_.setContentsMargins(m, m, m, m)
        self.update()

    def paintEvent(self, event):
        m = self.margin
        if not m:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        inner = QRectF(self.content.geometry())
        # 바깥에서 안쪽으로 갈수록 진해지는 1px 고리를 겹쳐 흐린 그림자를 흉내 낸다(아래쪽으로 조금 치우침).
        for i in range(m):
            t = (i + 1) / m
            color = QColor(0, 0, 0, int(theme.WINDOW_SHADOW_ALPHA * t * t))
            painter.setPen(QPen(color, 1))
            painter.setBrush(Qt.NoBrush)
            grow = m - i
            ring = inner.adjusted(-grow, -grow + theme.WINDOW_SHADOW_OFFSET_Y, grow, grow)
            painter.drawRoundedRect(ring, grow, grow)
        # 내용 바로 바깥 1px 외곽선: 밝은 바탕 위에서도 창 경계가 뚜렷하게 보이게 한다.
        painter.setPen(QPen(QColor(theme.WINDOW_OUTLINE), 1))
        painter.drawRect(inner.adjusted(-0.5, -0.5, 0.5, 0.5))

    def _edges(self, pos):
        m = self.margin
        if not m:
            return Qt.Edges()
        edges = Qt.Edges()
        if pos.x() < m:
            edges |= Qt.LeftEdge
        elif pos.x() >= self.width() - m:
            edges |= Qt.RightEdge
        if pos.y() < m:
            edges |= Qt.TopEdge
        elif pos.y() >= self.height() - m:
            edges |= Qt.BottomEdge
        return edges

    def mouseMoveEvent(self, event):
        edges = self._edges(event.position().toPoint())
        cursor = _CURSORS.get(edges)
        if cursor is None:
            self.unsetCursor()
        else:
            self.setCursor(cursor)

    def leaveEvent(self, event):
        self.unsetCursor()

    def mousePressEvent(self, event):
        edges = self._edges(event.position().toPoint())
        if event.button() == Qt.LeftButton and edges:
            self.window().windowHandle().startSystemResize(edges)
