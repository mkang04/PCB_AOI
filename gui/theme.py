"""대시보드의 색·글꼴·크기 값과 앱 전체 QSS (pcb-aoi-gui-design 1.2~1.3, 2.x).

2026-11-16 개편: 색 값은 유지하고, 이미지 영역만 어두운 작업대로 바꿨다.
그라데이션은 로고 마크와 진행 바에만 쓴다.
"""

from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase

ASSETS = Path(__file__).resolve().parent / "assets"

# 1.2 기본 색 (유지)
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
PURPLE_HOVER = "#6E4C75"      # 주 버튼 마우스 올림 (보라를 조금 어둡게)

# 어두운 이미지 작업대 (개편 시 추가)
WORKBENCH_BG = "#1C1C1F"      # 이미지 칸 바탕(영상 양옆 여백 포함)
WORKBENCH_GAP = "#2C2C31"     # 칸 사이 구분선
WORKBENCH_TEXT = "#E6E6EA"    # 칸 제목
WORKBENCH_TEXT_SUB = "#A3A3AD"  # 칸 설명·범례·빈 칸 문구 (작업대 바탕 대비 약 7:1)

# 1.2 이미지 위 표시
BBOX_DEFECT = "#FF2D2D"
BBOX_GT = "#1FBF5B"
BBOX_GT_LABEL_BG = "#2F7D4F"   # 미검출 정답 이름표 바탕(흰 글자 대비를 위해 양호 글자색 사용)
# 정답 점선 아래 어두운 테두리: 흰 바탕(기판 빈 곳)에서도 초록 점선이 보이게 한다
BBOX_GT_HALO = WORKBENCH_BG
BBOX_GT_HALO_WIDTH = 4
BBOX_GT_OFFSET = 4   # 정답 BBox를 화면 기준 이만큼(px) 바깥으로 그려 결함 BBox에 가리지 않게 한다
# 마우스 위치 표시(다른 칸의 같은 좌표): 미니맵 보이는 영역 표시와 같은 진한 회색 + 흰 외곽선
CURSOR_MARK = TEXT
CURSOR_MARK_OUTLINE = "#FFFFFF"
CURSOR_MARK_ARM = 10   # 십자 팔 길이(px)
CURSOR_MARK_GAP = 3    # 가운데 비워 둘 반지름(px), 표시가 결함 픽셀을 가리지 않게 한다
CURSOR_MARK_WIDTH = 3  # 십자(포인터) 굵기, 흰 외곽선은 이보다 2px 굵게
CURSOR_GUIDE_DASH = 4  # 기준선(1px)의 흰/진한 회색 번갈이 길이(px): 흰 바탕·검은 동박 어디서나 보인다
BBOX_WIDTH = 2
BBOX_SELECTED_WIDTH = 3
BBOX_SELECTED_FILL_ALPHA = 0.15
BBOX_LABEL_PT = 10
# 전체 후보 칸의 임계값 미만 후보: 결함 빨강·정답 초록·분홍·보라와 헷갈리지 않는 주황 점선
BBOX_LOW = "#F5A524"
# 기준·검사 겹쳐 보기: 결함 빨강·정답 초록·분홍·보라를 피한 파랑/노랑(색각 이상에서도 구분되는 짝)
OVERLAY_TEMP_ONLY = "#1E6FFF"   # 기준(temp)에만 있는 배선: 끊김·결손 쪽
OVERLAY_TEST_ONLY = "#F2B700"   # 검사(test)에만 있는 배선: 붙음·돌기·잔동 쪽

# 1.2 상태 색: (글자, 바탕, 테두리)
STATUS = {
    "ok": ("#2F7D4F", "#E6F3EA", "#A9D3B6"),
    "review": ("#9A5B13", "#FFF1DD", "#E3C08F"),
    "failed": ("#A8322D", "#FBE9E7", "#E0ABA6"),
    "info": ("#805B87", "#F3ECF5", "#D4C3D8"),
}

# 1.3 글꼴
FONT_PATH = Path("C:/Windows/Fonts/malgun.ttf")
# 굵은 글꼴 파일도 등록한다. 없으면 Qt가 획을 늘려 굵게 흉내 내는데, 색 있는 글자·일부 크기에서 굵게 보이지 않는다.
FONT_BOLD_PATH = Path("C:/Windows/Fonts/malgunbd.ttf")
FONT_BODY_PT = 10.5
FONT_TITLE_PT = 11.5
FONT_CAPTION_PT = 9.5
FONT_SECTION_PT = 9.5
FONT_LOG_PT = 9.5
FONT_LOG_FAMILY = "Consolas"

# 배치 (px)
MIN_WIDTH, MIN_HEIGHT = 1280, 720
TOPBAR_HEIGHT = 56
STATUSBAR_HEIGHT = 34
WINDOW_SHADOW_MARGIN = 12    # 창 둘레 그림자 여백(px), 이 여백을 끌어 크기를 바꾼다
WINDOW_SHADOW_ALPHA = 60    # 그림자 가장 진한 곳의 불투명도(0~255)
WINDOW_SHADOW_OFFSET_Y = 3   # 그림자를 아래로 치우치게 하는 양(px)
WINDOW_OUTLINE = "#C9C9C9"   # 창 외곽 1px 선
LOG_DRAWER_HEIGHT = 180      # 바텀시트 안 로그 글 영역 높이
LOG_SHEET_HEADER = 34        # 바텀시트 손잡이·제목 줄 높이
LOG_SHEET_MS = 220           # 바텀시트 열기·닫기 애니메이션 시간
SEGMENT_MS = 260             # 보기 전환 흰 칸이 미끄러지는 시간 (OutCubic)
POPUP_IN_MS = 180            # 드롭다운 목록이 나타나는 시간 (OutCubic, 투명도 + 아래로 미끄러짐)
POPUP_OUT_MS = 110           # 드롭다운 목록이 사라지는 시간 (InCubic, 투명도)
POPUP_SLIDE_PX = 8           # 드롭다운 목록이 내려오는 거리
FOLD_MS = 240                # 접기 구역(모델 정보) 펼치기·접기 시간 (높이 + 투명도)
SLIDE_MS = 280               # 상단 탭 화면 전환 시간 (OutCubic, 밀기 + 교차 흐림)
SLIDE_PX = 36                # 탭 전환 때 화면이 밀리는 거리
SLIDE_OUT_PART = 0.35        # 이전 화면이 빠지는 구간 (전체 시간 대비)
SLIDE_IN_START = 0.2         # 새 화면이 들어오기 시작하는 지점 (전체 시간 대비)
ZOOM_MS = 340                # 오류 모음 썸네일 → 검사 보기 확대 전환 시간 (OutCubic)
ZOOM_WAIT_MS = 1200          # 검사 화면 준비를 기다리는 최대 시간 (넘으면 그대로 전환)
ZOOM_RADIUS = 8.0            # 확대 시작 시 모서리 반경 (썸네일 카드와 같음)
ZOOM_SCRIM = "#1C1C1F"       # 확대 전환 때 뒤의 오류 모음을 덮는 막 색 (workbench_bg)
ZOOM_SCRIM_ALPHA = 0.35      # 막의 최대 불투명도
PANEL_RATIO, PANEL_MIN, PANEL_MAX = 0.24, 340, 460
CELL_GAP = 2
PANEL_PADDING_PX = 20
RADIUS_PX = 8


def asset(name):
    # QSS url()용 경로 (공백이 있어 따옴표로 감싼다)
    return '"' + (ASSETS / name).as_posix() + '"'


def configure_font(app):
    # 오프스크린 환경에서도 한글을 표시하도록 맑은 고딕 파일을 등록한다(3-2-1과 같은 방식).
    font = QFont(app.font())
    font.setPointSizeF(FONT_BODY_PT)
    if FONT_PATH.exists():
        families = QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(str(FONT_PATH)))
        if families:
            font.setFamily(families[0])
    if FONT_BOLD_PATH.exists():
        QFontDatabase.addApplicationFont(str(FONT_BOLD_PATH))
    app.setFont(font)


def _status_rules():
    rules = []
    for name, (text, back, border) in STATUS.items():
        rules.append(f'QLabel#Badge[state="{name}"] {{ color: {text}; background: {SURFACE}; border: 1px solid {border}; }}')
        rules.append(f'QLabel#StateDot[state="{name}"] {{ background: {text}; }}')
    return "\n".join(rules)


QSS = f"""
* {{ outline: none; }}
QWidget {{ color: {TEXT}; font-size: {FONT_BODY_PT}pt; }}
QWidget#Root {{ background: {BG}; }}
QMainWindow {{ background: transparent; }}
QToolTip {{ background: {TEXT}; color: #FFFFFF; border: none; padding: 5px 8px; font-size: {FONT_CAPTION_PT}pt; }}

/* 상단 바 */
QFrame#TopBar {{ background: {SURFACE}; border: none; border-bottom: 1px solid {BORDER}; }}
QFrame#LogoMark {{ background: {GRADIENT}; border-radius: 4px; }}
QLabel#AppTitle {{ font-size: {FONT_TITLE_PT}pt; font-weight: bold; }}
QFrame#VRule {{ background: {BORDER}; }}
QLabel#StateText {{ color: {TEXT_SUB}; font-size: {FONT_CAPTION_PT}pt; }}
QLabel#StateDot {{ border-radius: 4px; }}

/* 버튼: 기본은 테두리 없는 버튼, 주 버튼만 보라 */
QPushButton {{ background: transparent; border: 2px solid transparent; border-radius: 6px; padding: 4px 8px; color: {TEXT}; }}
QPushButton:hover {{ background: {IMAGE_BG}; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton[keyFocus="true"] {{ border-color: {ACCENT_PURPLE}; }}
QPushButton:disabled {{ color: #B5B5B5; }}
QPushButton#Icon {{ padding: 4px; }}
QPushButton#WinButton, QPushButton#WinClose {{ background: transparent; border: none; border-radius: 4px; padding: 6px 10px; }}
QPushButton#WinButton:hover {{ background: {BORDER}; }}
QPushButton#WinClose:hover {{ background: #E81123; }}
QPushButton#Primary {{ background: {ACCENT_PURPLE}; color: #FFFFFF; font-weight: bold; padding: 5px 16px;
    border: 2px solid {ACCENT_PURPLE}; }}
QPushButton#Primary:hover {{ background: {PURPLE_HOVER}; border-color: {PURPLE_HOVER}; }}
QPushButton#Primary[keyFocus="true"] {{ border-color: {TEXT}; }}
QPushButton#Primary:disabled {{ background: {IMAGE_BG}; color: {TEXT_SUB}; border-color: {IMAGE_BG}; }}
QPushButton#Primary[running="true"] {{ background: {SURFACE}; color: {ACCENT_PURPLE}; border-color: {ACCENT_PURPLE}; }}
QPushButton#Link {{ color: {TEXT_SUB}; font-size: {FONT_CAPTION_PT}pt; padding: 1px 4px; }}
QPushButton#Link:hover {{ color: {ACCENT_PURPLE}; background: transparent; }}

/* 보기 전환: 회색 홈 안의 흰 선택 칸 */
QFrame#Segmented {{ background: {IMAGE_BG}; border-radius: 8px; }}
QFrame#Segmented QPushButton {{ color: {TEXT_SUB}; padding: 3px 12px; border-radius: 6px; }}
QFrame#Segmented QPushButton:hover {{ color: {TEXT}; background: transparent; }}
QFrame#Segmented QPushButton:checked {{ background: transparent; color: {TEXT}; font-weight: bold; }}
QFrame#SegmentedThumb {{ background: {SURFACE}; border-radius: 6px; }}
QFrame#Segmented QPushButton[keyFocus="true"] {{ border-color: {ACCENT_PURPLE}; }}

/* 선택 칸 */
QComboBox {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px; padding: 5px 10px; min-height: 20px; }}
QComboBox:hover {{ border-color: #CFCFCF; }}
QComboBox:focus, QComboBox:on {{ border-color: {ACCENT_PURPLE}; }}
QComboBox[invalid="true"] {{ border-color: {STATUS["failed"][0]}; }}
QComboBox[invalid="true"] QLineEdit {{ color: {STATUS["failed"][0]}; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url({asset("chevron-down.svg")}); width: 14px; height: 14px; }}
QComboBox QLineEdit {{ background: transparent; border: none; padding: 0; }}
QComboBox QAbstractItemView {{ background: {SURFACE}; border: 1px solid {BORDER}; padding: 4px;
    selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT}; outline: none; }}

/* 체크박스 */
QCheckBox {{ background: transparent; spacing: 8px; color: {TEXT}; border: 2px solid transparent;
    border-radius: 6px; padding: 2px 4px; }}
QCheckBox[keyFocus="true"] {{ border-color: {ACCENT_PURPLE}; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; }}
QCheckBox::indicator:unchecked {{ background: {SURFACE}; border: 1px solid #BDBDBD; }}
QCheckBox::indicator:unchecked:hover {{ border-color: {ACCENT_PURPLE}; }}
QCheckBox::indicator:checked {{ background: {ACCENT_PURPLE}; border: 1px solid {ACCENT_PURPLE};
    image: url({asset("check.svg")}); }}

/* 이미지 작업대 */
QWidget#Workbench {{ background: {WORKBENCH_GAP}; }}
QFrame#ImageCell {{ background: {WORKBENCH_BG}; border: none; }}
QLabel#CellTitle {{ color: {WORKBENCH_TEXT}; font-weight: bold; background: transparent; }}
QFrame#ImageCell QCheckBox {{ color: {WORKBENCH_TEXT_SUB}; font-size: {FONT_CAPTION_PT}pt; }}
QFrame#ImageCell QCheckBox:checked {{ color: {WORKBENCH_TEXT}; }}
QLabel#CellCaption {{ color: {WORKBENCH_TEXT_SUB}; font-size: {FONT_CAPTION_PT}pt; background: transparent; }}

/* 오른쪽 패널 */
QFrame#SidePanel {{ background: {SURFACE}; border: none; border-left: 1px solid {BORDER}; }}
QLabel#PanelId {{ font-size: 13pt; font-weight: bold; }}
QLabel#Section {{ color: {TEXT_SUB}; font-size: {FONT_SECTION_PT}pt; font-weight: bold; }}
QLabel#Caption {{ color: {TEXT_SUB}; font-size: {FONT_CAPTION_PT}pt; }}
QLabel#SectionTitle {{ color: {TEXT_SUB}; font-size: {FONT_SECTION_PT}pt; font-weight: bold; }}
QLabel#Kbd {{ color: {TEXT}; background: {IMAGE_BG}; border: 1px solid {BORDER}; border-radius: 4px;
    font-size: {FONT_CAPTION_PT}pt; padding: 0px 5px; min-width: 12px; }}
QLabel#Body {{ background: transparent; }}
QLabel#Count {{ font-size: {FONT_TITLE_PT}pt; font-weight: bold; }}
QLabel#Badge {{ border-radius: 10px; padding: 2px 10px; font-size: {FONT_CAPTION_PT}pt; font-weight: bold; }}
{_status_rules()}
QLabel#Notice {{ color: {STATUS["failed"][0]}; background: {STATUS["failed"][1]}; border: none;
    border-radius: 6px; padding: 8px 10px; }}
QLabel#Info {{ color: {STATUS["info"][0]}; background: {STATUS["info"][1]}; border: none;
    border-radius: 6px; padding: 8px 10px; }}
QToolButton#Fold {{ background: transparent; border: 2px solid transparent; border-radius: 6px; color: {TEXT_SUB};
    font-size: {FONT_SECTION_PT}pt; font-weight: bold; padding: 1px 4px; }}
QToolButton#Fold:hover {{ color: {ACCENT_PURPLE}; }}
QToolButton#Fold[keyFocus="true"] {{ color: {ACCENT_PURPLE}; border-color: {ACCENT_PURPLE}; }}

/* 표: 테두리·격자 없이 행 간격으로 구분 */
QTableWidget {{ background: {SURFACE}; border: 2px solid transparent; border-radius: 6px; gridline-color: transparent;
    selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT}; }}
QTableWidget[keyFocus="true"] {{ border-color: {ACCENT_PURPLE}; }}
QTableWidget::item {{ padding: 0 4px; border-bottom: 1px solid #F0F0F0; }}
QTableWidget::item:hover {{ background: #FAF3F6; }}
QTableWidget::item:selected {{ background: {ACCENT_SOFT}; color: {TEXT}; }}
QHeaderView::section {{ background: {SURFACE}; color: {TEXT_SUB}; border: none; border-bottom: 1px solid {BORDER};
    padding: 6px 4px; font-size: {FONT_CAPTION_PT}pt; font-weight: bold; }}
QTableCornerButton::section {{ background: {SURFACE}; border: none; }}

/* 임계값 슬라이더 (이미지 위가 아닌 패널 조작이라 보라를 쓴다) */
QSlider#Threshold::groove:horizontal {{ background: {BORDER}; height: 4px; border-radius: 2px; }}
QSlider#Threshold::sub-page:horizontal {{ background: {ACCENT_PURPLE}; border-radius: 2px; }}
QSlider#Threshold::handle:horizontal {{ background: {SURFACE}; border: 2px solid {ACCENT_PURPLE};
    width: 12px; height: 12px; margin: -6px 0; border-radius: 8px; }}
QSlider#Threshold:focus::handle:horizontal {{ background: {ACCENT_SOFT}; }}

/* 오류 모아보기 */
QFrame#GalleryPage {{ background: {BG}; }}
QListWidget#Gallery {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: {RADIUS_PX}px; padding: 8px; }}
QListWidget#Gallery::item {{ color: {TEXT}; font-size: {FONT_CAPTION_PT}pt; border: 2px solid transparent;
    border-radius: 6px; padding: 4px; }}
QListWidget#Gallery::item:hover {{ background: {IMAGE_BG}; }}
QListWidget#Gallery::item:selected {{ background: {ACCENT_SOFT}; color: {TEXT}; border-color: {ACCENT_PURPLE}; }}

/* 모델 비교 화면 */
QWidget#ComparePage {{ background: {BG}; }}
QFrame#CompareCard {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: {RADIUS_PX}px; }}
QLabel#PanelTitle {{ font-size: {FONT_TITLE_PT}pt; font-weight: bold; }}
QFrame#CompareCard[current="true"] {{ border: 1px solid {STATUS["info"][2]}; }}
QLabel#PanelTitleMuted {{ font-size: {FONT_TITLE_PT}pt; font-weight: bold; color: {TEXT_SUB}; }}
QFrame#KpiTile {{ background: {BG}; border: 1px solid {BORDER}; border-radius: 6px; }}
QLabel#KpiName {{ color: {TEXT_SUB}; font-size: {FONT_CAPTION_PT}pt; background: transparent; }}
QLabel#KpiValue {{ color: {TEXT}; font-size: 15pt; font-weight: bold; background: transparent; }}
/* Qt QSS는 font-size만 바꾸는 규칙이 굵기를 기본값으로 되돌리므로 굵기를 다시 적는다. */
QLabel#KpiValue[accent="true"] {{ color: {ACCENT_PURPLE}; font-size: 18pt; font-weight: bold; }}
QFrame#KpiTile[accent="true"] {{ background: {ACCENT_SOFT}; border: 1px solid {STATUS["info"][2]}; }}
QLabel#KpiName[accent="true"] {{ color: {ACCENT_PURPLE}; font-weight: bold; }}
QLabel#Warn {{ color: {STATUS["review"][0]}; background: {STATUS["review"][1]}; border: none;
    border-radius: 6px; padding: 8px 10px; font-weight: bold; }}
QLabel#CompareNote {{ color: {TEXT}; }}
QLabel#CompareSource {{ color: {TEXT_SUB}; font-size: 8.5pt; }}

/* 상태 줄과 로그 */
QFrame#StatusBar {{ background: {SURFACE}; border: none; border-top: 1px solid {BORDER}; }}
QLabel#LastLog {{ color: {TEXT_SUB}; font-size: {FONT_CAPTION_PT}pt; }}
QLabel#LastLog[error="true"] {{ color: {STATUS["failed"][0]}; }}
QFrame#LogSheet {{ background: {SURFACE}; border: 1px solid {BORDER}; border-bottom: none;
    border-top-left-radius: 12px; border-top-right-radius: 12px; }}
QFrame#SheetHandle {{ background: #CFCFCF; border: none; border-radius: 2px; }}
QTextEdit#Log {{ background: transparent; border: none;
    font-family: {FONT_LOG_FAMILY}; font-size: {FONT_LOG_PT}pt; padding: 0px 12px 8px 12px; }}
QProgressBar {{ background: {IMAGE_BG}; border: none; border-radius: 2px; }}
QProgressBar::chunk {{ background: {GRADIENT}; border-radius: 2px; }}

QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #D6D6D6; border-radius: 3px; min-height: 24px; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #D6D6D6; border-radius: 3px; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; width: 0; }}
"""
