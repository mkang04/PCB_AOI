"""대시보드의 색·글꼴 값과 앱 전체 QSS (pcb-aoi-gui-design 1.2~1.3, 2.2)."""

from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase

# 1.2 기본 색
BG = "#F9F9F9"
SURFACE = "#FFFFFF"
IMAGE_BG = "#F2F2F2"
BORDER = "#E3E3E3"
TEXT = "#2B2B2B"
TEXT_SUB = "#6B6B6B"
ACCENT_PINK = "#E88CA1"
ACCENT_PURPLE = "#805B87"
ACCENT_SOFT = "#F6E6EC"
GRADIENT = f"qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACCENT_PINK}, stop:1 {ACCENT_PURPLE})"

# 1.2 이미지 위 표시
BBOX_DEFECT = "#FF2D2D"
BBOX_GT = "#1FBF5B"
BBOX_WIDTH = 2
BBOX_SELECTED_WIDTH = 3
BBOX_SELECTED_FILL_ALPHA = 0.15
BBOX_LABEL_PT = 10

# 1.2 상태 색: (글자, 바탕, 테두리)
STATUS = {
    "ok": ("#2F7D4F", "#E6F3EA", "#A9D3B6"),
    "review": ("#9A5B13", "#FFF1DD", "#E3C08F"),
    "failed": ("#A8322D", "#FBE9E7", "#E0ABA6"),
    "info": ("#805B87", "#F3ECF5", "#D4C3D8"),
}

# 1.3 글꼴
FONT_PATH = Path("C:/Windows/Fonts/malgun.ttf")
FONT_HEADER_PT = 16
FONT_TITLE_PT = 12
FONT_BODY_PT = 11
FONT_CAPTION_PT = 10
FONT_LOG_PT = 10
FONT_LOG_FAMILY = "Consolas"

# 1.4~1.5 배치 (기준 1920×1080 대비 비율)
BASE_WIDTH, BASE_HEIGHT = 1920, 1080
MIN_WIDTH, MIN_HEIGHT = 1280, 720
HEADER_RATIO = 0.06
TOOLBAR_RATIO = 0.06
LOG_RATIO = 0.18
IMAGE_AREA_RATIO = 0.78
GAP_PX = 16
PANEL_PADDING_PX = 12
RADIUS_PX = 8


def configure_font(app):
    # 오프스크린 환경에서도 한글을 표시하도록 맑은 고딕 파일을 등록한다(3-2-1과 같은 방식).
    font = QFont(app.font())
    font.setPointSize(FONT_BODY_PT)
    if FONT_PATH.exists():
        families = QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(str(FONT_PATH)))
        if families:
            font.setFamily(families[0])
    app.setFont(font)


def _status_rules():
    rules = []
    for name, (text, back, border) in STATUS.items():
        rules.append(f'QLabel#Badge[state="{name}"] {{ color: {text}; background: {back};'
                     f' border: 1px solid {border}; }}')
    return "\n".join(rules)


QSS = f"""
QWidget {{ color: {TEXT}; font-size: {FONT_BODY_PT}pt; }}
QMainWindow, QWidget#Root, QWidget#Content {{ background: {BG}; }}

QFrame#Header {{ background: {GRADIENT}; border-radius: {RADIUS_PX}px; }}
QLabel#HeaderTitle {{ color: #FFFFFF; font-size: {FONT_HEADER_PT}pt; font-weight: bold; background: transparent; }}
QLabel#HeaderCaption {{ color: #FFFFFF; font-size: {FONT_TITLE_PT}pt; font-weight: bold; background: transparent; }}

QFrame#Toolbar, QFrame#Panel, QFrame#ImageCell, QFrame#LogPanel {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: {RADIUS_PX}px; }}

QLabel#PanelTitle, QLabel#CellTitle {{ font-size: {FONT_TITLE_PT}pt; font-weight: bold; background: transparent; border: none; }}
QLabel#Caption {{ color: {TEXT_SUB}; font-size: {FONT_CAPTION_PT}pt; background: transparent; border: none; }}
QLabel#Body {{ background: transparent; border: none; }}
QLabel#Count {{ font-size: {FONT_TITLE_PT}pt; font-weight: bold; background: transparent; border: none; }}

QLabel#Badge {{ border-radius: 6px; padding: 3px 10px; font-size: {FONT_CAPTION_PT}pt; font-weight: bold; }}
{_status_rules()}
QLabel#Notice {{ color: {STATUS["failed"][0]}; background: {STATUS["failed"][1]};
    border: 1px solid {STATUS["failed"][2]}; border-radius: 6px; padding: 6px 8px; }}

QPushButton {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px; padding: 5px 14px; }}
QPushButton:hover {{ background: {ACCENT_SOFT}; }}
QPushButton:focus {{ border: 1px solid {ACCENT_PURPLE}; }}
QPushButton:disabled {{ color: #B5B5B5; background: {BG}; }}
QPushButton:checked {{ background: {ACCENT_SOFT}; border: 1px solid {ACCENT_PURPLE}; color: {ACCENT_PURPLE}; font-weight: bold; }}
QPushButton#Primary {{ background: {GRADIENT}; color: #FFFFFF; font-size: {FONT_TITLE_PT}pt; font-weight: bold; border: none; padding: 5px 18px; }}
QPushButton#Primary:hover {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #DE7C93, stop:1 #73507A); }}
QPushButton#Primary:disabled {{ background: #D9CFDB; color: #FFFFFF; }}

QComboBox {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px 8px; }}
QComboBox:focus {{ border: 1px solid {ACCENT_PURPLE}; }}
QComboBox QAbstractItemView {{ background: {SURFACE}; selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT}; }}
QCheckBox {{ background: transparent; spacing: 6px; }}
QCheckBox::indicator:checked {{ background: {ACCENT_PURPLE}; border: 1px solid {ACCENT_PURPLE}; border-radius: 3px; }}
QCheckBox::indicator:unchecked {{ background: {SURFACE}; border: 1px solid #BDBDBD; border-radius: 3px; }}

QTableWidget {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px; gridline-color: {BORDER};
    selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT}; }}
QTableWidget::item:hover {{ background: {ACCENT_SOFT}; }}
QHeaderView::section {{ background: {BG}; color: {TEXT_SUB}; border: none; border-bottom: 1px solid {BORDER};
    padding: 4px 6px; font-size: {FONT_CAPTION_PT}pt; font-weight: bold; }}
QTableWidget#Candidates QHeaderView::section {{ padding: 4px 3px; }}
QTableCornerButton::section {{ background: {BG}; border: none; }}

QTextEdit#Log {{ background: {SURFACE}; border: none; font-family: {FONT_LOG_FAMILY}; font-size: {FONT_LOG_PT}pt; }}
QProgressBar {{ background: {BG}; border: 1px solid {BORDER}; border-radius: 5px; text-align: center;
    color: {TEXT}; font-size: {FONT_CAPTION_PT}pt; }}
QProgressBar::chunk {{ background: {GRADIENT}; border-radius: 4px; }}

QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: #D6D6D6; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; }}
QScrollBar::handle:horizontal {{ background: #D6D6D6; border-radius: 4px; min-width: 24px; }}
"""
