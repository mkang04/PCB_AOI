"""대시보드 실행: python -m gui [--dataset 검출데이터셋] [--runs YOLO학습폴더]"""

import argparse
import sys
from pathlib import Path

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication

from . import data, theme
from .main_window import MainWindow


def main():
    parser = argparse.ArgumentParser(description="PCB AOI 검사 대시보드 (AKAZE 정합 + YOLO11s 두 모델)")
    parser.add_argument("--dataset", type=Path, default=data.DEFAULT_DATASET,
                        help="manifest.json이 있는 검출 데이터셋 (기본: dataset/DeepPCB-resplit/warped_inverse_H, 틀어진 검사 영상)")
    parser.add_argument("--runs", type=Path, default=data.DEFAULT_RUNS,
                        help="모델별 학습 폴더(<aligned_H|warped_inverse_H>/yolo_날짜시간)의 상위 폴더. 모델마다 가장 최근 완료된 학습을 쓴다 "
                             "(기본: outputs/yolo_resplit_experiment/training)")
    args = parser.parse_args()
    app = QApplication(sys.argv)
    # Qt 기본 드롭다운 스크롤 효과는 끄고 widgets/motion.py의 애니메이션만 쓴다.
    app.setEffectEnabled(Qt.UI_AnimateCombo, False)
    theme.configure_font(app)
    app.setStyleSheet(theme.QSS)
    window = MainWindow(args.dataset, args.runs)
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
