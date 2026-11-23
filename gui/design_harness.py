"""디자인 확인용 실행 파일: 화면을 오프스크린으로 그려 스크린샷을 저장한다.

python -m gui.design_harness --id 00041200 [--threshold 0.3] [--select 0] [--gt] [--all] [--width 1920 --height 1080]
--all을 주면 전체 영상 검출(필터 집계)이 끝날 때까지 기다린다.
저장 위치: outputs/dashboard/screens/
"""

import argparse
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from . import data, theme  # noqa: E402
from .main_window import MainWindow  # noqa: E402


def wait(app, condition, timeout=600):
    end = time.time() + timeout
    while time.time() < end and not condition():
        app.processEvents()
        time.sleep(.02)
    app.processEvents()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id")
    parser.add_argument("--threshold", type=float, help="신뢰도 임계값 (0.05 간격)")
    parser.add_argument("--select", type=int, help="결과 목록에서 선택할 결함 index")
    parser.add_argument("--gt", action="store_true", help="[정답 표시] 켜기")
    parser.add_argument("--all", action="store_true", help="전체 영상 검출이 끝날 때까지 기다리기")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()

    app = QApplication(sys.argv)
    # Qt 기본 드롭다운 스크롤 효과는 끄고 widgets/motion.py의 애니메이션만 쓴다.
    app.setEffectEnabled(Qt.UI_AnimateCombo, False)
    theme.configure_font(app)
    app.setStyleSheet(theme.QSS)
    window = MainWindow()
    window.resize(args.width, args.height)
    window.show()
    shown = lambda: window.state != "running" and window.result is not None  # noqa: E731
    wait(app, shown)
    if args.all:
        wait(app, lambda: window.indexed)
    if args.id:
        window.combo.lineEdit().setText(args.id)
        window.find_id()
        wait(app, lambda: shown() and window.result["id"] == args.id)
    if args.threshold is not None:
        window.panel.slider.setValue(round(args.threshold / .05))
    if args.gt:
        window.gt_check.setChecked(True)
    if args.select is not None:
        window.panel.select(args.select)
        window.highlight(args.select)
    app.processEvents()
    out = data.OUTPUT_DIR / "screens"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{window.result['id'] if window.result else 'none'}_{args.width}x{args.height}"
    window.grab().save(str(out / f"{name}_inspect.png"))
    window.center.setCurrentIndex(1)
    app.processEvents()
    window.grab().save(str(out / f"{name}_compare.png"))
    print("state:", window.state, "| log:")
    print(window.log.text.toPlainText())
    window.close()


if __name__ == "__main__":
    main()
