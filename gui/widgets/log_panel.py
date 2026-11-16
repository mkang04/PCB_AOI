"""로그 창과 진행 바 (pcb-aoi-gui-design 1.8)."""

import html
from datetime import datetime

from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QTextEdit, QVBoxLayout

from .. import theme

STAGES = ("로드", "정합", "추출", "평가", "저장", "오류")


class LogPanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("LogPanel")
        title = QLabel("로그")
        title.setObjectName("PanelTitle")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setFixedWidth(320)
        self.progress.setFormat("%p%")
        self.progress.hide()
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(self.progress)
        self.text = QTextEdit()
        self.text.setObjectName("Log")
        self.text.setReadOnly(True)
        layout = QVBoxLayout(self)
        pad = theme.PANEL_PADDING_PX
        layout.setContentsMargins(pad, pad - 4, pad, pad - 4)
        layout.setSpacing(4)
        layout.addLayout(head)
        layout.addWidget(self.text, 1)

    def add(self, stage, message):
        # 한 줄 형식: [HH:MM:SS] [단계] 메시지, 오류 줄은 실패 글자 색
        color = theme.STATUS["failed"][0] if stage == "오류" else theme.TEXT
        line = f"[{datetime.now():%H:%M:%S}] [{stage}] {message}"
        self.text.append(f'<span style="color:{color}; white-space:pre;">{html.escape(line)}</span>')
        bar = self.text.verticalScrollBar()
        bar.setValue(bar.maximum())

    def set_progress(self, visible, value=0):
        self.progress.setVisible(visible)
        self.progress.setValue(value)
