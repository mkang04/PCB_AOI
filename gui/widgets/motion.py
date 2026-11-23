"""화면 움직임: 보기 전환 흰 칸 미끄러짐, 드롭다운 팝업 페이드·슬라이드, 접기 구역 높이 애니메이션,
오류 모음 → 검사 보기 확대 전환.

시간과 이징은 theme.py 상수를 쓴다. 알고리즘 코드는 없다.
"""

from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QEvent, QObject, QParallelAnimationGroup, QPoint,
                            QPropertyAnimation, QRect, QRectF, QTimer, QVariantAnimation)
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import QComboBox, QFrame, QGraphicsOpacityEffect, QListView, QWidget

from .. import theme


class SegmentedThumb(QFrame):
    """보기 전환 홈 안에서 선택된 버튼 뒤를 따라 움직이는 흰 칸.

    버튼은 투명하게 두고 이 칸이 버튼 아래에서 미끄러진다. 창 크기·글자 폭이 바뀌면 애니메이션 없이 맞춘다.
    """

    def __init__(self, host, group):
        super().__init__(host)
        self.setObjectName("SegmentedThumb")
        self.group = group
        self.lower()
        self.animation = QPropertyAnimation(self, b"geometry", self)
        self.animation.setDuration(theme.SEGMENT_MS)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)
        group.idToggled.connect(self._on_toggled)
        host.installEventFilter(self)
        for button in group.buttons():
            button.installEventFilter(self)

    def _target(self):
        button = self.group.checkedButton()
        return button.geometry() if button is not None else QRect()

    def _on_toggled(self, _id, checked):
        if not checked:
            return
        target = self._target()
        if not self.isVisible() or self.geometry().isEmpty():
            self.setGeometry(target)
            self.show()
            return
        self.animation.stop()
        self.animation.setStartValue(self.geometry())
        self.animation.setEndValue(target)
        self.animation.start()

    def eventFilter(self, watched, event):
        # 배치가 바뀌면(창 폭, 좁은 창의 짧은 이름, 굵은 글자) 목표 위치를 다시 맞춘다.
        if event.type() in (QEvent.Resize, QEvent.Move, QEvent.Show, QEvent.LayoutRequest):
            target = self._target()
            if self.animation.state() == QAbstractAnimation.Running:
                self.animation.setEndValue(target)
            else:
                self.setGeometry(target)
        return False


class AnimatedComboBox(QComboBox):
    """목록이 위에서 살짝 내려오며 나타나고, 닫을 때는 흐려지며 사라지는 선택 칸.

    입력형 선택 칸의 자동 완성 목록도 같은 방식으로 나타난다.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._closing = False
        self._fade_out = None

    def showPopup(self):
        if self._fade_out is not None:
            self._fade_out.stop()
            self._fade_out = None
        self._closing = False
        super().showPopup()
        popup_in(self.view().window())

    def hidePopup(self):
        popup = self.view().window()
        if self._closing or not popup.isVisible():
            return super().hidePopup()
        self._closing = True
        fade = QPropertyAnimation(popup, b"windowOpacity", self)
        fade.setDuration(theme.POPUP_OUT_MS)
        fade.setStartValue(popup.windowOpacity())
        fade.setEndValue(0.0)
        fade.setEasingCurve(QEasingCurve.InCubic)
        fade.finished.connect(self._finish_hide)
        self._fade_out = fade
        fade.start()

    def _finish_hide(self):
        self._fade_out = None
        if self._closing:
            QComboBox.hidePopup(self)
            self.view().window().setWindowOpacity(1.0)
            self._closing = False

    def setCompleter(self, completer):
        super().setCompleter(completer)
        _watch_popup(completer)

    def setEditable(self, editable):
        super().setEditable(editable)
        if editable and self.completer() is not None:
            _watch_popup(self.completer())


def popup_in(window):
    """팝업 창을 투명·조금 위에서 시작해 제자리로 내려오며 나타나게 한다."""
    end = window.pos()
    window.setWindowOpacity(0.0)
    window.move(end - QPoint(0, theme.POPUP_SLIDE_PX))
    group = QParallelAnimationGroup(window)
    for prop, start, stop in ((b"windowOpacity", 0.0, 1.0), (b"pos", end - QPoint(0, theme.POPUP_SLIDE_PX), end)):
        animation = QPropertyAnimation(window, prop, group)
        animation.setDuration(theme.POPUP_IN_MS)
        animation.setStartValue(start)
        animation.setEndValue(stop)
        animation.setEasingCurve(QEasingCurve.OutCubic)
        group.addAnimation(animation)
    group.start(QAbstractAnimation.DeleteWhenStopped)


class _PopupWatcher(QObject):
    # 자동 완성 목록은 QComboBox가 아니라 QCompleter가 띄우므로 Show 이벤트에서 애니메이션을 건다.
    def eventFilter(self, watched, event):
        if event.type() == QEvent.Show:
            popup_in(watched)
        return False


def _watch_popup(completer):
    popup = completer.popup()
    if popup is None:
        # 자동 완성 목록은 처음 쓸 때 만들어진다. 미리 만들어 붙여 애니메이션을 걸 수 있게 한다.
        completer.setPopup(QListView())
        popup = completer.popup()
    if popup.property("motionWatched"):
        return
    popup.setProperty("motionWatched", True)
    watcher = _PopupWatcher(popup)
    popup.installEventFilter(watcher)


class Collapsible(QObject):
    """접기 구역: 펼칠 때 높이가 0에서 내용 높이까지 늘어나며 흐릿하던 내용이 선명해지고,
    접을 때는 줄어들며 흐려진 뒤 숨는다. 패널 맨 아래 구역이라 펼치면 제목 줄과 내용이 위로 올라온다.
    """

    def __init__(self, box):
        super().__init__(box)
        self.box = box
        self.fade = QGraphicsOpacityEffect(box)
        self.fade.setOpacity(1.0)
        self.fade.setEnabled(False)   # 움직이는 동안만 켠다(평소 그리기 비용 없음)
        box.setGraphicsEffect(self.fade)
        self.animation = QParallelAnimationGroup(self)
        self.height = QPropertyAnimation(box, b"maximumHeight", self.animation)
        self.opacity = QPropertyAnimation(self.fade, b"opacity", self.animation)
        for animation in (self.height, self.opacity):
            animation.setDuration(theme.FOLD_MS)
            self.animation.addAnimation(animation)
        self.animation.finished.connect(self._finished)
        self.opened = False

    def set_open(self, opened):
        self.opened = opened
        self.animation.stop()
        current = self.box.height() if self.box.isVisible() else 0
        start_opacity = self.fade.opacity() if self.box.isVisible() else 0.0
        self.fade.setEnabled(True)
        if opened:
            self.box.setMaximumHeight(current)
            self.fade.setOpacity(start_opacity)
            self.box.show()
            end, end_opacity, curve = self.box.sizeHint().height(), 1.0, QEasingCurve.OutCubic
        else:
            # 펼침과 같은 곡선을 써야 두 구역이 맞바뀔 때(모델 정보 ↔ 단축키) 가운데 목록 높이가 출렁이지 않는다.
            end, end_opacity, curve = 0, 0.0, QEasingCurve.OutCubic
        self.height.setStartValue(current)
        self.height.setEndValue(end)
        self.opacity.setStartValue(start_opacity)
        self.opacity.setEndValue(end_opacity)
        for animation in (self.height, self.opacity):
            animation.setEasingCurve(curve)
        self.animation.start()

    def running(self):
        return self.animation.state() == QAbstractAnimation.Running

    def _finished(self):
        self.fade.setEnabled(False)
        if self.opened:
            # 펼친 뒤에는 높이 제한을 풀어 내용(모델 정보 줄 수)이 바뀌어도 잘리지 않게 한다.
            self.box.setMaximumHeight(16777215)
        else:
            self.box.hide()


class ZoomTransition(QWidget):
    """보기 전환 덮개. 두 가지 방식이 있다.

    - 확대(zoom): 오류 모음 썸네일 → 검사 보기. 누르는 순간 오류 모음 화면을 고정해 덮고(hold), 검사 화면이
      준비되면(play) 누른 썸네일 자리에서 검사 화면이 화면 전체로 커진다. 뒤의 오류 모음에는 옅은 막이 덮인다.
    - 밀기(slide): 상단 탭 전환. 이전 화면은 반대쪽으로 조금 밀리며 흐려지고, 새 화면은 탭 방향에서
      미끄러져 들어오며 선명해진다.
    그리기는 캡처 두 장만 쓴다(실제 위젯에 그래픽 효과를 걸지 않는다).
    """

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.before = self.after = None
        self.origin = QRectF()
        self.progress = 0.0
        self.mode, self.direction = "zoom", 1
        self.animation = QVariantAnimation(self)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.setDuration(theme.ZOOM_MS)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)
        self.animation.valueChanged.connect(self._step)
        self.animation.finished.connect(self._done)
        # 검사 화면이 늦게 준비돼도 화면이 멈춰 보이지 않게 일정 시간 뒤에는 그대로 재생한다.
        self.timeout = QTimer(self)
        self.timeout.setSingleShot(True)
        self.timeout.setInterval(theme.ZOOM_WAIT_MS)
        self.waiting = None
        self.timeout.timeout.connect(lambda: self.waiting and self.play(self.waiting()))
        # QStackedWidget은 보기를 바꿀 때 새 페이지를 맨 위로 올린다. 그러면 이 덮개가 페이지 뒤에 가려지므로
        # 보기가 바뀔 때마다 다시 맨 위로 올린다.
        if hasattr(host, "currentChanged"):
            host.currentChanged.connect(self._keep_on_top)
        self.hide()

    def _keep_on_top(self, *_):
        if self.isVisible():
            self.raise_()

    def hold(self, before, origin, grab_after, mode="zoom", direction=1):
        """before: 이전 화면 캡처, origin: 확대 시작 영역(host 좌표, 밀기는 무시), grab_after: 새 화면 캡처 함수,
        direction: 밀기 방향(1 = 오른쪽 탭으로, -1 = 왼쪽 탭으로)."""
        self.animation.stop()
        self.before, self.after, self.origin, self.progress = before, None, QRectF(origin), 0.0
        self.mode, self.direction = mode, direction
        self.animation.setDuration(theme.ZOOM_MS if mode == "zoom" else theme.SLIDE_MS)
        self.waiting = grab_after
        self.setGeometry(self.host.rect())
        self.raise_()
        self.show()
        self.update()
        self.timeout.start()

    def play(self, after):
        if not self.isVisible() or self.animation.state() == QAbstractAnimation.Running:
            return
        self.timeout.stop()
        self.waiting = None
        self.after = after
        self.raise_()
        self.animation.start()

    def is_holding(self):
        return self.isVisible() and self.animation.state() != QAbstractAnimation.Running

    def _step(self, value):
        # 멈춘 애니메이션의 시간을 바꾸면(setDuration) Qt가 이전 진행값을 다시 보낸다.
        # 그 값으로 그리면 재생 전에 막이 번쩍이므로 재생 중일 때만 받는다.
        if self.animation.state() != QAbstractAnimation.Running:
            return
        self.progress = float(value)
        self.update()

    def _done(self):
        self.progress = 0.0
        self.hide()
        self.before = self.after = None

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.Antialiasing)
        full = QRectF(self.rect())
        t = self.progress
        if self.mode == "slide":
            self._paint_slide(painter, full, t)
            return
        if self.before is not None:
            # 오류 모음 캡처는 불투명하게 깔아 뒤의 실제 검사 화면이 비치지 않게 하고,
            # 진행에 따라 옅은 막을 덮어 뒤로 물러나 보이게 한다.
            painter.drawPixmap(full, self.before, QRectF(self.before.rect()))
            scrim = QColor(theme.ZOOM_SCRIM)
            scrim.setAlphaF(theme.ZOOM_SCRIM_ALPHA * t)
            painter.fillRect(full, scrim)
        if self.after is None:
            return
        # 썸네일 영역 → 전체 영역으로 직사각형을 보간하고, 모서리 반경도 줄여 간다.
        rect = QRectF(self.origin.x() + (full.x() - self.origin.x()) * t,
                      self.origin.y() + (full.y() - self.origin.y()) * t,
                      self.origin.width() + (full.width() - self.origin.width()) * t,
                      self.origin.height() + (full.height() - self.origin.height()) * t)
        radius = theme.ZOOM_RADIUS * (1.0 - t)
        clip = QPainterPath()
        clip.addRoundedRect(rect, radius, radius)
        painter.setOpacity(min(1.0, 0.6 + t * 1.6))   # 처음부터 거의 불투명하게 해 겹쳐 보이지 않게 한다
        painter.setClipPath(clip)
        painter.drawPixmap(rect, self.after, QRectF(self.after.rect()))

    def _paint_slide(self, painter, full, t):
        # 바탕을 먼저 칠해 덮개 뒤의 실제 페이지가 비치지 않게 한다.
        painter.fillRect(full, QColor(theme.BG))
        # 두 화면을 동시에 교차시키면 어두운 작업대와 밝은 표가 반씩 겹쳐 지저분하므로,
        # 이전 화면은 앞 구간에서 빠르게 빠지고 새 화면은 그 뒤에 들어온다(fade through).
        shift = theme.SLIDE_PX * self.direction
        out_t = min(1.0, t / theme.SLIDE_OUT_PART)
        in_t = max(0.0, (t - theme.SLIDE_IN_START) / (1.0 - theme.SLIDE_IN_START))
        if self.before is not None and out_t < 1.0:
            painter.setOpacity(1.0 - out_t)
            painter.drawPixmap(full.translated(-shift * out_t * 0.5, 0), self.before, QRectF(self.before.rect()))
        if self.after is not None and in_t > 0.0:
            painter.setOpacity(in_t)
            painter.drawPixmap(full.translated(shift * (1.0 - in_t), 0), self.after, QRectF(self.after.rect()))
