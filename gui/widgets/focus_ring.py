"""키보드 포커스 표시: Tab·Shift+Tab·단축키로 포커스가 들어온 위젯에만 keyFocus 속성을 켠다.

창이 열릴 때 Qt가 첫 버튼에 자동으로 주는 포커스나 마우스 클릭 포커스에는 보라 테두리를 그리지 않는다
(QSS는 `:focus` 대신 `[keyFocus="true"]`로 테두리를 칠한다).
"""

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QWidget

KEYBOARD_REASONS = (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason)


class FocusRing(QObject):
    def eventFilter(self, watched, event):
        kind = event.type()
        if kind in (QEvent.FocusIn, QEvent.FocusOut) and isinstance(watched, QWidget):
            keyboard = kind == QEvent.FocusIn and event.reason() in KEYBOARD_REASONS
            if bool(watched.property("keyFocus")) != keyboard:
                watched.setProperty("keyFocus", keyboard)
                # 동적 속성은 다시 polish해야 QSS에 반영된다.
                watched.style().unpolish(watched)
                watched.style().polish(watched)
                watched.update()
        return False


def install(app):
    """앱 전체에 한 번만 건다."""
    if app.property("focusRingInstalled"):
        return
    app.setProperty("focusRingInstalled", True)
    ring = FocusRing(app)
    app.installEventFilter(ring)
