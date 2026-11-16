"""화면 아래 상태 줄(마지막 로그 한 줄·진행 바)과 펼쳐 보는 로그 서랍 (pcb-aoi-gui-design 1.8)."""

import html
from datetime import datetime

from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPropertyAnimation, QRect, QSize, Qt
from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import (QFrame, QGraphicsDropShadowEffect, QHBoxLayout, QLabel, QProgressBar, QPushButton,
                               QSizePolicy, QTextEdit, QVBoxLayout, QWidget)

from .. import theme

STAGES = ("로드", "정합", "추출", "평가", "저장", "오류")


class LogPanel(QWidget):
    def __init__(self):
        super().__init__()
        # 로그 바텀시트: 배치에 넣지 않고 화면 위에 덮어 띄운다. 상태 줄 뒤에서 위로 미끄러져 나온다.
        # 이미지 칸 크기가 바뀌지 않아 영상을 다시 그리지 않고 확대 위치도 유지된다.
        self.text = QTextEdit()
        self.text.setObjectName("Log")
        self.text.setReadOnly(True)
        self.sheet = QFrame()
        self.sheet.setObjectName("LogSheet")
        self.sheet.setAttribute(Qt.WA_StyledBackground, True)
        handle = QFrame()
        handle.setObjectName("SheetHandle")
        handle.setFixedSize(36, 4)
        title = QLabel("로그")
        title.setObjectName("SectionTitle")
        hint = QLabel("Esc 또는 [로그]로 닫기")
        hint.setObjectName("Caption")
        head = QHBoxLayout()
        head.setContentsMargins(12, 0, 12, 0)
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(hint)
        sheet_layout = QVBoxLayout(self.sheet)
        sheet_layout.setContentsMargins(0, 8, 0, 0)
        sheet_layout.setSpacing(6)
        sheet_layout.addWidget(handle, 0, Qt.AlignHCenter)
        sheet_layout.addLayout(head)
        sheet_layout.addWidget(self.text, 1)
        shadow = QGraphicsDropShadowEffect(self.sheet)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, -4)
        shadow.setColor(QColor(0, 0, 0, 40))
        self.sheet.setGraphicsEffect(shadow)
        self.sheet.hide()
        self.is_open = False
        self.host = None
        self.animation = QPropertyAnimation(self.sheet, b"pos", self)
        self.animation.setDuration(theme.LOG_SHEET_MS)
        self.animation.finished.connect(self._on_animation_finished)

        self.bar = QFrame()
        self.bar.setObjectName("StatusBar")
        self.bar.setFixedHeight(theme.STATUSBAR_HEIGHT)
        self.left = QHBoxLayout()            # 메인 창이 데이터 폴더 버튼을 넣는 자리
        self.left.setContentsMargins(0, 0, 0, 0)
        self.last = QLabel("")
        self.last.setObjectName("LastLog")
        # 긴 줄이 상태 줄을 밀어내지 않도록 폭을 따라 잘리게 한다.
        self.last.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setFixedSize(160, 4)
        self.progress.hide()
        self.toggle = QPushButton("로그")
        self.toggle.setObjectName("Link")
        self.toggle.setIcon(QIcon(str(theme.ASSETS / "chevron-up.svg")))
        self.toggle.setIconSize(QSize(12, 12))
        self.toggle.setLayoutDirection(Qt.RightToLeft)
        self.toggle.setToolTip("전체 로그 펼치기·접기")
        self.toggle.clicked.connect(self.toggle_drawer)
        row = QHBoxLayout(self.bar)
        row.setContentsMargins(12, 0, 12, 0)
        row.setSpacing(12)
        row.addLayout(self.left)
        row.addWidget(self.last, 1)
        row.addWidget(self.progress, 0, Qt.AlignVCenter)
        row.addWidget(self.toggle)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.bar)

    def attach_sheet(self, host):
        """바텀시트를 host(창의 중앙 위젯) 위에 띄운다. 상태 줄(이 위젯)은 시트보다 위에 둔다."""
        self.host = host
        self.sheet.setParent(host)
        self.sheet.hide()
        host.installEventFilter(self)

    def _sheet_rect(self, opened):
        # 닫힌 자리: 상태 줄 바로 뒤(가려짐), 열린 자리: 상태 줄 바로 위
        top = self.mapTo(self.host, QPoint(0, 0)).y()
        height = theme.LOG_SHEET_HEADER + theme.LOG_DRAWER_HEIGHT
        return QRect(0, top - height if opened else top, self.host.width(), height)

    def eventFilter(self, obj, event):
        # 창 크기가 바뀌면 열린 시트의 자리와 폭을 맞춘다.
        if obj is self.host and event.type() == QEvent.Resize and self.sheet.isVisible():
            self.animation.stop()
            self.sheet.setGeometry(self._sheet_rect(self.is_open))
        return False

    def toggle_drawer(self):
        self.set_open(not self.is_open)

    def set_open(self, opened):
        if self.host is None or opened == self.is_open:
            return
        self.is_open = opened
        self.toggle.setIcon(QIcon(str(theme.ASSETS / ("chevron-down.svg" if opened else "chevron-up.svg"))))
        self.toggle.setToolTip("로그 닫기 (Esc)" if opened else "전체 로그 펼치기")
        start = self.sheet.pos() if self.sheet.isVisible() else self._sheet_rect(False).topLeft()
        target = self._sheet_rect(opened)
        self.sheet.setGeometry(QRect(start, target.size()))
        if opened:
            self.sheet.show()
            self.sheet.raise_()
            self.raise_()   # 상태 줄이 시트 위에 있어야 '뒤에서 나오는' 모양이 된다
            bar = self.text.verticalScrollBar()
            bar.setValue(bar.maximum())
        self.animation.stop()
        self.animation.setEasingCurve(QEasingCurve.OutCubic if opened else QEasingCurve.InCubic)
        self.animation.setStartValue(start)
        self.animation.setEndValue(target.topLeft())
        self.animation.start()

    def _on_animation_finished(self):
        if not self.is_open:
            self.sheet.hide()

    def add(self, stage, message):
        # 한 줄 형식: [HH:MM:SS] [단계] 메시지, 오류 줄은 실패 글자 색
        color = theme.STATUS["failed"][0] if stage == "오류" else theme.TEXT
        line = f"[{datetime.now():%H:%M:%S}] [{stage}] {message}"
        self.text.append(f'<span style="color:{color}; white-space:pre;">{html.escape(line)}</span>')
        bar = self.text.verticalScrollBar()
        bar.setValue(bar.maximum())
        # 상태 줄에는 마지막 한 줄만 보여준다.
        self.last.setText(line)
        self.last.setToolTip(line)
        self.last.setProperty("error", stage == "오류")
        self.last.style().unpolish(self.last)
        self.last.style().polish(self.last)

    def set_progress(self, visible, value=0):
        self.progress.setVisible(visible)
        self.progress.setValue(value)
