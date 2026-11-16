"""디자인 확인용 실행 파일: 화면을 오프스크린으로 그려 스크린샷을 저장한다.

python -m gui.design_harness --id 00041200 [--inspect] [--width 1920 --height 1080]
저장 위치: outputs/dashboard/screens/
"""

import argparse
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from . import data, theme  # noqa: E402
from .main_window import MainWindow  # noqa: E402


def wait(app, condition, timeout=60):
    end = time.time() + timeout
    while time.time() < end and not condition():
        app.processEvents()
        time.sleep(.02)
    app.processEvents()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id")
    parser.add_argument("--inspect", action="store_true", help="[검사 시작]까지 실행")
    parser.add_argument("--select", type=int, help="결과 목록에서 선택할 후보 index")
    parser.add_argument("--gt", action="store_true", help="[정답 표시] 켜기")
    parser.add_argument("--features", action="store_true", help="[특징점]·[매칭 선] 켜기")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()

    app = QApplication(sys.argv)
    theme.configure_font(app)
    app.setStyleSheet(theme.QSS)
    window = MainWindow()
    window.resize(args.width, args.height)
    window.show()
    loaded = lambda: window.result is not None and not window._old_workers  # noqa: E731
    wait(app, loaded)
    if args.id:
        wait(app, lambda: bool(window.summary))
        if args.id not in [s.id for s in window.visible]:
            # 기본 필터(오검출·미검출 있음)에 없는 영상이면 '전체'로 바꿔서 찾는다.
            window.filter_combo.setCurrentIndex(0)
            wait(app, loaded)
        ids = [s.id for s in window.visible]
        window.combo.setCurrentIndex(ids.index(args.id))
        wait(app, lambda: loaded() and window.result["id"] == args.id)
    if args.inspect:
        window.start()
        wait(app, lambda: window.state != "running")
    if args.gt:
        window.gt_check.setChecked(True)
    if args.features:
        window.feature_check.setChecked(True)
        window.link_check.setChecked(True)
        # 매칭 안 된 특징점은 백그라운드로 다시 찾으므로 끝날 때까지 기다린다.
        wait(app, lambda: window.result is None or window.result.get("keypoints") is not None)
    if args.select is not None:
        window.panel.select(args.select)
        window.highlight(args.select)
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
