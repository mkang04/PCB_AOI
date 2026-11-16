"""대시보드 실행: python -m gui [--root 데이터폴더]"""

import argparse
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from . import data, theme
from .main_window import MainWindow


def main():
    parser = argparse.ArgumentParser(description="PCB AOI 검사 대시보드")
    parser.add_argument("--root", type=Path, default=data.DEFAULT_DATA_ROOT,
                        help="akaze_inspection·DeepPCB·warped_persp0가 있는 폴더 (기본: dataset)")
    args = parser.parse_args()
    app = QApplication(sys.argv)
    theme.configure_font(app)
    app.setStyleSheet(theme.QSS)
    window = MainWindow(args.root)
    # 화면에 들어가는 가장 큰 16:9 크기(화면의 90%)로 연다.
    screen = app.primaryScreen().availableGeometry()
    width = max(theme.MIN_WIDTH, min(int(screen.width() * .9), int(screen.height() * .9) * 16 // 9))
    window.resize(width, width * 9 // 16)
    window.show()
    # 테두리 없는 창이 터미널·편집기 뒤에 열려 안 보이는 일이 없도록 맨 앞으로 올린다.
    window.raise_()
    window.activateWindow()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
