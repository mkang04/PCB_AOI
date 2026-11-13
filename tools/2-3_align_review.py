"""PCBData 정합 결과 검토 도구 (PySide6).

2-2_align_pcbdata.py가 만든 dataset/PCBData_aligned의 정합 결과를 눈으로 확인하고,
'검토 필요(review)' 항목을 직접 통과 또는 실패로 분류한다.

화면
  왼쪽  : 판정별 목록 (전체 / 통과 / 검토 필요 / 실패 / 수동 분류)
  오른쪽: 템플릿, 원본 test, 정합 결과, 겹쳐 보기 2장(원본·정합), 판정 정보와 실패 이유

겹쳐 보기 색
  검정 = 두 영상 모두 구리, 흰색 = 두 영상 모두 바탕
  자홍 = 템플릿에만 구리, 초록 = 검사 영상에만 구리
  → 테두리를 따라 얇은 색 띠가 보이면 어긋난 것이다. 색 띠가 적을수록 잘 맞은 것이다.

분류 결과
  통과: 추정한 변환을 적용해 aligned.png와 valid_mask.png를 다시 만들고 status = ok로 바꾼다.
  실패: 원본 test를 그대로 aligned.png로 두고 status = failed로 바꾼다.
  되돌리기: 자동 판정(auto_status)으로 되돌린다.
  처음 판정은 auto_status에, 수동 분류는 manual에 기록한다. 원본 PCBData는 건드리지 않는다.

보기 전환 (왼쪽 위 '보기')
  정합 확인     : 위 설명대로 정합이 잘 됐는지 본다.
  특징점 · 매칭 : temp와 test의 AKAZE 특징점(파란 원)과, 짝지어진 특징점을 이은 선을 본다.
                  초록 = 내점(RANSAC이 맞다고 본 짝), 빨강 = 바깥점(버려진 짝). 왼쪽 test, 오른쪽 temp.
                  특징점은 저장돼 있지 않아 2-2_align_pcbdata.py와 같은 설정으로 다시 계산한다.
  결함 후보 확인: 2-1_diff_candidates.py 결과(outputs/diff_candidates_pcbaligned_trainval, _test)를 본다.
                  무시한 배선 경계(edge_mask), 후보 마스크, 후보·정답 박스, TP/FP/FN을 보여준다.

단축키: P = 통과, F = 실패, U = 되돌리기, ↑/↓ = 이전/다음 항목

실행: python tools/2-3_align_review.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton,
                               QDialog, QScrollArea, QTextBrowser, QVBoxLayout, QWidget)

import importlib
import sys

# 도구 파일 이름 앞에 번호(예: 0-1_)가 붙어 일반 import로는 불러올 수 없으므로, 파일 이름으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parent))
_akaze_register = importlib.import_module("1-1_akaze_register")
estimate, extract = _akaze_register.estimate, _akaze_register.extract
_align_pcbdata = importlib.import_module("2-2_align_pcbdata")
create_akaze, find_matches, local_summary, refine_local = _align_pcbdata.create_akaze, _align_pcbdata.find_matches, _align_pcbdata.local_summary, _align_pcbdata.refine_local
_make_warped = importlib.import_module("0-1_make_warped")
PROJECT_ROOT, imread_gray, imwrite = _make_warped.PROJECT_ROOT, _make_warped.imread_gray, _make_warped.imwrite

DEFAULT_ALIGNED = PROJECT_ROOT / "dataset" / "PCBData_aligned"
DEFAULT_CANDIDATES = [PROJECT_ROOT / "outputs" / f"diff_candidates_pcbaligned_{split}" for split in ("trainval", "test")]
VIEWS = [("align", "정합 확인"), ("matches", "특징점 · 매칭"), ("candidates", "결함 후보 확인")]
# 매칭 선 색 (BGR)
COLOR_INLIER = (0, 160, 0)
COLOR_OUTLIER = (40, 40, 230)
COLOR_KEYPOINT = (230, 120, 0)
# 결함 후보 박스 색 (BGR)
COLOR_TP = (0, 170, 0)          # 정답과 짝지어진 후보
COLOR_FP = (255, 0, 255)        # 헛후보
COLOR_GT_MISSED = (0, 200, 255)  # 놓친 정답
COLOR_GT_FOUND = (150, 150, 150)  # 찾은 정답 (얇은 회색)
STATUS_KO = {"ok": "통과", "review": "검토 필요", "failed": "실패"}
STATUS_COLOR = {"ok": "#16a34a", "review": "#d97706", "failed": "#dc2626"}
FILTERS = [("all", "전체"), ("ok", "통과"), ("review", "검토 필요"), ("failed", "실패"), ("manual", "수동 분류한 것")]


# ---------------------------------------------------------------- 실패·검토 이유 설명
def explain(record):
    """판정 이유를 사람이 읽을 수 있는 문장으로 바꾼다."""
    reason = record.get("reason", "")
    manual = record.get("manual")
    if manual:
        decision = "통과" if manual["decision"] == "pass" else "실패"
        text = f"<b>수동 검토에서 {decision}로 분류함</b> ({manual['time']})"
        if manual.get("note"):
            text += f"<br>메모: {manual['note']}"
        auto = record.get("auto_reason")
        if auto:
            text += f"<br><br>자동 판정 당시 이유: {explain({'reason': auto, 'status': record['auto_status'], **_metrics(record)})}"
        return text
    if record.get("registration_skipped"):
        return (f"원본 test의 흰 바탕 비율이 {record.get('white_ratio', 0):.2f}%로 기준(99.7%) 이상이다. "
                "흰 바탕에 결함 점만 있는 영상이라 맞출 배선이 거의 없고 결함이 뚜렷하므로, "
                "정합을 생략하고 통과로 처리했다. aligned.png는 원본 test 그대로다.")
    if record["status"] == "ok":
        return "내점 수, 내점 분포 범위, 변환 크기가 모두 기준을 통과해 정합을 적용했다."
    if reason.startswith("특징점 기술자가 부족"):
        return ("템플릿 또는 test 영상에서 AKAZE 특징점을 하나도 찾지 못했다. "
                "배선 패턴이 거의 없는 단조로운 영상이라 '눈에 띄는 점'이 없는 경우다.")
    if reason.startswith("대응점 부족"):
        count = reason.split(":")[-1].strip()
        return (f"두 영상의 특징점을 짝지었지만, 비율 검사와 중복 제거를 통과한 짝이 {count}뿐이다. "
                "변환을 구하려면 최소 4쌍이 필요하다. 같은 모양이 반복되는 패턴이라 "
                "어느 점과 짝인지 헷갈린 경우가 많다.")
    if reason.startswith("변환 추정 실패"):
        return (f"짝 {record.get('matches', '?')}쌍이 있었지만, RANSAC이 3px 안에서 서로 맞는 짝을 "
                "4쌍 이상 찾지 못했다. 짝 대부분이 틀린 짝이었다는 뜻이다.")
    if reason.startswith("유효하지 않은 변환"):
        return "계산된 변환 행렬에 무한대 같은 비정상 값이 들어 있었다."
    if reason.startswith("내점 수 또는 분포 범위 부족"):
        return (f"변환은 구했지만 믿기 어렵다. 내점 {record.get('inliers', '?')}개 (기준 10개 이상), "
                f"내점 분포 범위 {record.get('inlier_coverage', 0) * 100:.1f}% (기준 10% 이상). "
                "점이 적거나 한 구석에 몰려 있으면 나머지 영역이 틀어질 수 있다.")
    if reason.startswith("변환이 허용 한도를 넘음"):
        p = record.get("params", {})
        return (f"원본은 거의 맞춰져 있는데 추정한 변환이 너무 크다. 모서리 최대 이동 "
                f"{p.get('max_corner_shift_px', 0):.1f}px (한도 20px), 회전 {p.get('angle_deg', 0):.3f}°, "
                f"크기 {p.get('scale', 1):.4f}. 틀린 짝으로 계산된 변환일 가능성이 높다.")
    return reason or "이유 기록 없음"


def _metrics(record):
    keys = ("matches", "inliers", "inlier_coverage", "params")
    return {key: record[key] for key in keys if key in record}


# ---------------------------------------------------------------- 영상 도우미
def to_pixmap(image, width, height):
    image = np.ascontiguousarray(image)
    if image.ndim == 2:
        qimage = QImage(image.data, image.shape[1], image.shape[0], image.strides[0], QImage.Format_Grayscale8)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        qimage = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(qimage.copy()).scaled(width, height, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def compute_matches(template, test, options):
    """2-2_align_pcbdata.py와 같은 설정으로 특징점·매칭·내점을 다시 계산한다.

    align_pcbdata.register_pcb()와 같은 순서(추출 → 매칭 → RANSAC 유사 변환)이지만,
    실패한 쌍도 그 단계까지의 특징점과 짝을 보여 주려고 예외 없이 끝까지 계산한다.
    """
    cv2.setRNGSeed(0)
    detector = create_akaze(options.get("threshold", 0.001), options.get("nfeatures", 3000))
    kp_test, desc_test = extract(test, detector)
    kp_temp, desc_temp = extract(template, detector)
    result = {"kp_test": kp_test, "kp_temp": kp_temp, "matches": [], "inliers": None}
    if desc_test is None or desc_temp is None:
        return result
    # 정합 때 쓴 매칭 방식(위치 제한 / 전체)을 그대로 따른다. 옛 결과에는 match 옵션이 없어 전체 매칭으로 본다.
    radius = options.get("radius", 10.0) if options.get("match") == "guided" else None
    result["matches"] = find_matches(kp_test, desc_test, kp_temp, desc_temp, options.get("ratio", 0.75), radius)
    if len(result["matches"]) >= 4:
        src = np.float32([kp_test[m.queryIdx].pt for m in result["matches"]]).reshape(-1, 1, 2)
        dst = np.float32([kp_temp[m.trainIdx].pt for m in result["matches"]]).reshape(-1, 1, 2)
        _, mask = estimate(src, dst, "similarity", options.get("ransac", 3.0))
        if mask is not None:
            result["inliers"] = mask.ravel().astype(bool)
    return result


def draw_tpfp(image, result):
    """후보를 맞은 후보(초록)와 헛후보(자홍)로, 정답을 찾음(회색)과 놓침(노랑)으로 나눠 그린다."""
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for g in result.get("gt", []):
        x1, y1, x2, y2 = g["box"]
        if g["matched_candidate"] is None:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_GT_MISSED, 2)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_GT_FOUND, 1)
    for c in result.get("candidates", []):
        # 넓히기 전 박스(결함 픽셀에 딱 붙은 박스)로 그려야 어디가 잡혔는지 잘 보인다.
        x1, y1, x2, y2 = c.get("box_tight", c["box"])
        color = COLOR_TP if c["matched_gt"] is not None else COLOR_FP
        cv2.rectangle(canvas, (x1 - 1, y1 - 1), (x2, y2), color, 2 if c["matched_gt"] is None else 1)
    return canvas


def draw_keypoints(image, keypoints):
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for kp in keypoints:
        cv2.circle(canvas, (round(kp.pt[0]), round(kp.pt[1])), 3, COLOR_KEYPOINT, 1, cv2.LINE_AA)
    return canvas


def draw_matches(test, template, found, only_inliers):
    """왼쪽 test, 오른쪽 temp를 나란히 놓고 짝지어진 특징점을 선으로 잇는다."""
    height, width = test.shape
    gap = 16
    canvas = np.full((height, 2 * width + gap, 3), 255, np.uint8)
    # 선이 잘 보이도록 영상을 흐리게 깐다.
    for offset, image in ((0, test), (width + gap, template)):
        canvas[:, offset:offset + width] = cv2.cvtColor(cv2.addWeighted(image, 0.35, image, 0, 165), cv2.COLOR_GRAY2BGR)
    inliers = found["inliers"]
    order = sorted(range(len(found["matches"])), key=lambda i: bool(inliers is not None and inliers[i]))
    for i in order:  # 내점(초록)이 위에 그려지도록 바깥점부터 그린다
        match = found["matches"][i]
        is_inlier = inliers is not None and bool(inliers[i])
        if only_inliers and not is_inlier:
            continue
        x1, y1 = found["kp_test"][match.queryIdx].pt
        x2, y2 = found["kp_temp"][match.trainIdx].pt
        p1, p2 = (round(x1), round(y1)), (round(x2) + width + gap, round(y2))
        color = COLOR_INLIER if is_inlier else COLOR_OUTLIER
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 3, color, 1, cv2.LINE_AA)
    return canvas


def overlay(template, image):
    # B, G, R 순서: 템플릿만 구리(검정)면 자홍, 검사 영상만 구리면 초록이 된다.
    return cv2.merge([template, image, template])


def warp(test, matrix, shape):
    size = (shape[1], shape[0])
    aligned = cv2.warpPerspective(test, matrix, size, borderValue=255)
    valid = cv2.warpPerspective(np.full(test.shape, 255, np.uint8), matrix, size, flags=cv2.INTER_NEAREST)
    return aligned, valid


# ---------------------------------------------------------------- 데이터
class Store:
    def __init__(self, root, candidate_dirs=()):
        self.root = root
        self.candidate_dirs = [Path(d) for d in candidate_dirs]
        paths = sorted(p for p in root.glob("*.json") if p.stem != "summary")
        if not paths:
            raise SystemExit(f"정합 결과가 없습니다: {root}\n먼저 python tools/2-2_align_pcbdata.py --limit 0 을 실행하세요.")
        self.records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in paths}
        # 매칭을 다시 계산할 때 정합 때와 같은 설정을 쓴다.
        summary = root / "summary.json"
        self.options = json.loads(summary.read_text(encoding="utf-8")).get("options", {}) if summary.exists() else {}

    def save(self, record):
        (self.root / f"{record['id']}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
        self.update_summary()

    def update_summary(self):
        path = self.root / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        values = list(self.records.values())
        summary.update({
            "total": len(values),
            "ok": sum(r["status"] == "ok" for r in values),
            "review": sum(r["status"] == "review" for r in values),
            "failed": sum(r["status"] == "failed" for r in values),
            "applied_similarity": sum(r.get("applied") == "similarity" for r in values),
            "applied_identity": sum(r.get("applied") != "similarity" for r in values),
            "manual_reviewed": sum("manual" in r for r in values),
        })
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def candidate(self, pid):
        """2-1_diff_candidates.py 결과 폴더에서 이 쌍의 결과를 찾는다. 없으면 (None, None)."""
        if not hasattr(self, "_candidate_cache"):
            self._candidate_cache = {}
        if pid not in self._candidate_cache:
            found = (None, None)
            for folder in self.candidate_dirs:
                path = folder / pid / "candidates.json"
                if path.exists():
                    found = (folder / pid, json.loads(path.read_text(encoding="utf-8")))
                    break
            self._candidate_cache[pid] = found
        return self._candidate_cache[pid]

    def images(self, pid):
        folder = self.root / pid
        return imread_gray(folder / "temp.jpg"), imread_gray(folder / "test.jpg")

    def apply(self, record, use_transform):
        """통과면 추정 변환을, 아니면 원본 그대로를 aligned.png로 저장한다."""
        template, test = self.images(record["id"])
        matrix = np.array(record["H"]) if use_transform else np.eye(3)
        aligned, valid = warp(test, matrix, template.shape)
        imwrite(self.root / record["id"] / "aligned_global.png", aligned)
        # 2-2_align_pcbdata.py와 같게 2단계 칸별 ECC 정합을 적용한다 (정합 때 설정을 따름).
        grid = int(self.options.get("local_grid", 0) or 0)
        if grid:
            aligned, valid, shifts = refine_local(template, aligned, valid, grid,
                                                  float(self.options.get("local_max_shift", 5.0)))
            record["local"] = local_summary(shifts)
        imwrite(self.root / record["id"] / "aligned.png", aligned)
        imwrite(self.root / record["id"] / "valid_mask.png", valid)
        record["applied"] = "similarity" if use_transform else "identity"

    def decide(self, pid, decision, note=""):
        record = self.records[pid]
        record.setdefault("auto_status", record["status"])
        if "reason" in record and "auto_reason" not in record:
            record["auto_reason"] = record["reason"]
        record["manual"] = {"decision": decision, "note": note, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        if decision == "pass":
            record["status"] = "ok"
            record.pop("reason", None)
            self.apply(record, use_transform=True)
        else:
            record["status"] = "failed"
            record["reason"] = "수동 검토: 정합 불량"
            self.apply(record, use_transform=False)
        self.save(record)

    def revert(self, pid):
        record = self.records[pid]
        if "manual" not in record:
            return
        record["status"] = record.pop("auto_status")
        if "auto_reason" in record:
            record["reason"] = record.pop("auto_reason")
        record.pop("manual")
        self.apply(record, use_transform=record["status"] == "ok")
        self.save(record)


# ---------------------------------------------------------------- 화면
class ImagePanel(QWidget):
    def __init__(self, title):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-weight: bold;")
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumSize(300, 300)
        self.image.setStyleSheet("background: #e5e7eb;")
        layout.addWidget(self.title)
        layout.addWidget(self.image, 1)

        self.current = None
        self.image.setToolTip("더블클릭하면 크게 볼 수 있습니다")

    def show_image(self, image, caption=None):
        if caption:
            self.title.setText(caption)
        self.current = image
        if image is None:
            self.image.clear()
            self.image.setText("없음")
            return
        self.image.setPixmap(to_pixmap(image, max(self.image.width(), 200), max(self.image.height(), 200)))

    def mouseDoubleClickEvent(self, event):
        if self.current is not None:
            ZoomDialog(self.current, self.title.text(), self).exec()


class ZoomDialog(QDialog):
    """그림을 원본 픽셀 그대로 확대해서 본다 (스크롤 가능)."""

    def __init__(self, image, title, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"확대 보기 - {title}")
        self.resize(1300, 950)
        self.source = image
        self.scale = QComboBox()
        for factor in (1, 2, 3, 4, 6):
            self.scale.addItem(f"{factor}배", factor)
        self.scale.setCurrentIndex(1)
        self.scale.currentIndexChanged.connect(lambda _: self.render())
        self.label = QLabel()
        area = QScrollArea()
        area.setWidget(self.label)
        top = QHBoxLayout()
        top.addWidget(QLabel("배율"))
        top.addWidget(self.scale)
        top.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(area, 1)
        self.render()

    def render(self):
        factor = self.scale.currentData()
        # 픽셀 경계가 흐려지지 않게 최근접 보간으로 키운다.
        big = cv2.resize(self.source, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)
        self.label.setPixmap(to_pixmap(big, big.shape[1], big.shape[0]))
        self.label.adjustSize()


class ReviewWindow(QMainWindow):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.setWindowTitle(f"정합 결과 검토 - {store.root}")
        self.resize(1500, 950)

        # 왼쪽: 보기 전환 + 필터 + 목록 + 개수
        self.view = QComboBox()
        for key, label in VIEWS:
            self.view.addItem(label, key)
        self.view.currentIndexChanged.connect(lambda _: self.show_current())
        self.only_inliers = QCheckBox("내점(초록)만 보기")
        self.only_inliers.toggled.connect(lambda _: self.show_current())
        self.match_cache = {}
        self.filter = QComboBox()
        for key, label in FILTERS:
            self.filter.addItem(label, key)
        # 시그널이 넘기는 필터 번호가 keep(선택할 줄)으로 들어가지 않게 감싼다.
        self.filter.currentIndexChanged.connect(lambda _: self.refresh_list())
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self.show_current)
        self.counts = QLabel()
        left = QVBoxLayout()
        left.addWidget(QLabel("보기"))
        left.addWidget(self.view)
        left.addWidget(self.only_inliers)
        left.addWidget(QLabel("정합 판정"))
        left.addWidget(self.filter)
        self.search = QLineEdit()
        self.search.setPlaceholderText("ID 검색 (예: 12300)")
        self.search.textChanged.connect(lambda _: self.refresh_list())
        self.sort = QComboBox()
        self.sort.addItem("ID 순", "id")
        self.sort.addItem("헛후보(FP) 많은 순", "fp")
        self.sort.addItem("놓친 결함(FN) 많은 순", "fn")
        self.sort.currentIndexChanged.connect(lambda _: self.refresh_list())
        left.addWidget(self.search)
        left.addWidget(QLabel("정렬"))
        left.addWidget(self.sort)
        left.addWidget(self.list, 1)
        left.addWidget(self.counts)

        # 오른쪽: 영상 5장 + 정보
        self.panels = {key: ImagePanel(title) for key, title in (
            ("temp", "템플릿 (temp)"), ("test", "원본 test"), ("aligned", "정합 결과"),
            ("over_orig", "겹쳐 보기: 템플릿 + 원본 test"), ("over_aligned", "겹쳐 보기: 템플릿 + 정합 결과"))}
        grid = QGridLayout()
        grid.addWidget(self.panels["temp"], 0, 0)
        grid.addWidget(self.panels["test"], 0, 1)
        grid.addWidget(self.panels["aligned"], 0, 2)
        grid.addWidget(self.panels["over_orig"], 1, 0)
        grid.addWidget(self.panels["over_aligned"], 1, 1)
        # 특징점 · 매칭 보기에서만 쓰는 넓은 칸 (아래 줄 왼쪽 두 칸을 차지)
        self.panels["matches"] = ImagePanel("특징점 매칭")
        grid.addWidget(self.panels["matches"], 1, 0, 1, 2)
        self.panels["matches"].hide()
        self.info = QTextBrowser()
        grid.addWidget(self.info, 1, 2)
        for column in range(3):
            grid.setColumnStretch(column, 1)

        # 분류 버튼
        self.note = QLineEdit()
        self.note.setPlaceholderText("메모 (선택): 실패 이유 등")
        self.pass_button = QPushButton("통과 (P)")
        self.fail_button = QPushButton("실패 (F)")
        self.revert_button = QPushButton("자동 판정으로 되돌리기 (U)")
        self.pass_button.setStyleSheet(f"background: {STATUS_COLOR['ok']}; color: white; padding: 6px;")
        self.fail_button.setStyleSheet(f"background: {STATUS_COLOR['failed']}; color: white; padding: 6px;")
        self.pass_button.clicked.connect(lambda: self.decide("pass"))
        self.fail_button.clicked.connect(lambda: self.decide("fail"))
        self.revert_button.clicked.connect(self.revert)
        buttons = QHBoxLayout()
        buttons.addWidget(QLabel("검토 필요 항목 분류:"))
        buttons.addWidget(self.note, 1)
        buttons.addWidget(self.pass_button)
        buttons.addWidget(self.fail_button)
        buttons.addWidget(self.revert_button)

        right = QVBoxLayout()
        self.legend = QLabel()
        right.addWidget(self.legend)
        right.addLayout(grid, 1)
        right.addLayout(buttons)

        body = QHBoxLayout()
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(260)
        body.addWidget(left_widget)
        body.addLayout(right, 1)
        central = QWidget()
        central.setLayout(body)
        self.setCentralWidget(central)

        for key, slot in (("P", lambda: self.decide("pass")), ("F", lambda: self.decide("fail")),
                          ("U", self.revert)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(slot)

        # 처음에는 검토 필요 목록을 연다.
        self.filter.setCurrentIndex([key for key, _ in FILTERS].index("review"))
        self.refresh_list()

    # ---------------------------------------------------------- 목록
    def matches_filter(self, record):
        key = self.filter.currentData()
        if key == "all":
            return True
        if key == "manual":
            return "manual" in record
        return record["status"] == key

    def refresh_list(self, keep=None):
        self.list.blockSignals(True)
        self.list.clear()
        query = self.search.text().strip() if hasattr(self, "search") else ""
        sort_key = self.sort.currentData() if hasattr(self, "sort") else "id"
        pids = [pid for pid, record in self.store.records.items()
                if self.matches_filter(record) and (not query or query in pid)]
        if sort_key in ("fp", "fn"):
            # 결함 후보 결과가 없는 쌍은 맨 뒤로 보낸다.
            pids.sort(key=lambda pid: -((self.store.candidate(pid)[1] or {}).get(sort_key, -1)))
        for pid in pids:
            record = self.store.records[pid]
            mark = " ✎" if "manual" in record else ""
            result = self.store.candidate(pid)[1]
            counts = f"  FP {result['fp']} FN {result['fn']}" if result else ""
            item = QListWidgetItem(f"{pid}  {STATUS_KO[record['status']]}{mark}{counts}")
            item.setData(Qt.UserRole, pid)
            item.setForeground(QColor(STATUS_COLOR[record["status"]]))
            self.list.addItem(item)
        self.list.blockSignals(False)
        values = list(self.store.records.values())
        self.counts.setText(
            f"통과 {sum(r['status'] == 'ok' for r in values)} · "
            f"검토 필요 {sum(r['status'] == 'review' for r in values)} · "
            f"실패 {sum(r['status'] == 'failed' for r in values)}\n"
            f"수동 분류 {sum('manual' in r for r in values)} · 목록 {self.list.count()}개")
        if self.list.count():
            self.list.setCurrentRow(min(keep if keep is not None else 0, self.list.count() - 1))
        else:
            self.info.setHtml("목록이 비어 있습니다.")

    def current_id(self):
        item = self.list.currentItem()
        return item.data(Qt.UserRole) if item else None

    # ---------------------------------------------------------- 표시
    def show_current(self, *_):
        pid = self.current_id()
        if pid is None:
            return
        record = self.store.records[pid]
        template, test = self.store.images(pid)
        has_transform = "H" in record
        reviewable = record.get("auto_status", record["status"]) == "review" or "manual" in record
        self.pass_button.setEnabled(reviewable and has_transform)
        self.fail_button.setEnabled(reviewable)
        self.revert_button.setEnabled("manual" in record)
        self.note.setText(record.get("manual", {}).get("note", ""))
        view = self.view.currentData()
        self.only_inliers.setVisible(view == "matches")
        self.panels["matches"].setVisible(view == "matches")
        self.panels["over_orig"].setVisible(view != "matches")
        self.panels["over_aligned"].setVisible(view != "matches")
        if view == "candidates":
            self.show_candidates(pid, record, template)
            return
        if view == "matches":
            self.show_matches(pid, record, template, test)
            return
        self.legend.setText("겹쳐 보기 색: 검정 = 둘 다 구리 · 흰색 = 둘 다 바탕 · "
                            "<span style='color:#c026d3'>자홍 = 템플릿에만 구리</span> · "
                            "<span style='color:#16a34a'>초록 = 검사 영상에만 구리</span> "
                            "→ 테두리를 따라 색 띠가 보이면 어긋난 것")
        applied = record.get("applied") == "similarity"
        # 적용된 쌍은 저장된 최종 결과(1단계 + 2단계)를, 아니면 1단계 변환을 적용했을 때의 모습을 보여 준다.
        if applied:
            candidate = imread_gray(self.store.root / pid / "aligned.png")
        else:
            candidate = warp(test, np.array(record["H"]), template.shape)[0] if has_transform else None
        self.panels["temp"].show_image(template, "템플릿 (temp)")
        self.panels["test"].show_image(test, "원본 test")
        self.panels["over_orig"].show_image(overlay(template, test), "겹쳐 보기: 템플릿 + 원본 test")
        if candidate is None:
            self.panels["aligned"].show_image(None, "정합 결과 (변환을 구하지 못함)")
            self.panels["over_aligned"].show_image(None, "겹쳐 보기: 템플릿 + 정합 결과 (없음)")
        else:
            state = "적용됨" if applied else "미적용 · 통과로 분류하면 적용"
            self.panels["aligned"].show_image(candidate, f"정합 결과 ({state})")
            self.panels["over_aligned"].show_image(overlay(template, candidate),
                                                   f"겹쳐 보기: 템플릿 + 정합 결과 ({state})")
        self.info.setHtml(self.describe(record))

    def show_matches(self, pid, record, template, test):
        self.legend.setText("특징점: <span style='color:#0078e6'>파란 원</span> · 매칭 선: "
                            "<span style='color:#16a34a'>초록 = 내점 (RANSAC이 맞다고 본 짝)</span> · "
                            "<span style='color:#dc2626'>빨강 = 바깥점 (틀린 짝으로 버려진 것)</span> · "
                            "왼쪽 = test, 오른쪽 = temp")
        if pid not in self.match_cache:
            self.match_cache[pid] = compute_matches(template, test, self.store.options)
        found = self.match_cache[pid]
        inliers = found["inliers"]
        inlier_count = int(inliers.sum()) if inliers is not None else 0
        self.panels["temp"].show_image(draw_keypoints(template, found["kp_temp"]),
                                       f"템플릿 특징점 ({len(found['kp_temp'])}개)")
        self.panels["test"].show_image(draw_keypoints(test, found["kp_test"]),
                                       f"test 특징점 ({len(found['kp_test'])}개)")
        aligned = imread_gray(self.store.root / pid / "aligned.png")
        self.panels["aligned"].show_image(aligned, "aligned.png (현재 저장된 결과)")
        title = (f"매칭 선: 짝 {len(found['matches'])}쌍 · 내점 {inlier_count} · "
                 f"바깥점 {len(found['matches']) - inlier_count}")
        if self.only_inliers.isChecked():
            title += " (내점만 표시)"
        self.panels["matches"].show_image(draw_matches(test, template, found, self.only_inliers.isChecked()), title)
        note = ""
        if not found["matches"]:
            note = "<p style='color:#dc2626'>짝지어진 특징점이 없어 선이 없다.</p>"
        elif inliers is None:
            note = "<p style='color:#dc2626'>RANSAC이 변환을 구하지 못해 모든 짝이 빨강(바깥점)으로 보인다.</p>"
        self.info.setHtml(self.describe(record) + note +
                          "<p style='color:#555'>보는 법: 초록 선이 영상 전체에 고르게 퍼져 있고 서로 거의 평행하면 "
                          "정합을 믿을 수 있다. 초록 선이 적거나 한 구석에 몰려 있으면 검토가 필요하다.</p>")

    def show_candidates(self, pid, record, template):
        self.legend.setText("후보: <span style='color:#16a34a'>초록 = 맞은 후보(TP)</span> · "
                            "<span style='color:#c026d3'><b>자홍 = 헛후보(FP)</b></span> · "
                            "정답: 회색 = 찾음 · <span style='color:#ca8a04'><b>노랑 = 놓침(FN)</b></span> · "
                            "겹쳐 보기: 자홍 = 템플릿에만 구리, 초록 = 비교 영상에만 구리 · 더블클릭 = 확대")
        folder, result = self.store.candidate(pid)
        aligned = imread_gray(self.store.root / pid / "aligned.png")
        self.panels["temp"].show_image(template, "템플릿 (temp)")
        self.panels["test"].show_image(aligned, "비교한 영상 (aligned.png)")
        if folder is None:
            self.panels["aligned"].show_image(overlay(template, aligned), "겹쳐 보기: 템플릿 + 비교 영상")
            for key, title in (("over_orig", "후보 마스크"), ("over_aligned", "맞은 후보 · 헛후보 · 정답")):
                self.panels[key].show_image(None, f"{title} (결과 없음)")
            self.info.setHtml(f"<h3>{pid}</h3><p>결함 후보 결과가 없습니다. 먼저 실행하세요:<br>"
                              "python tools/2-1_diff_candidates.py --split trainval --source aligned "
                              "--aligned dataset/PCBData_aligned --out outputs/diff_candidates_pcbaligned_trainval<br>"
                              "(test도 같은 방식)</p>")
            return
        self.panels["aligned"].show_image(overlay(template, aligned), "겹쳐 보기: 템플릿 + 비교 영상")
        self.panels["over_orig"].show_image(imread_gray(folder / "mask.png"), "후보 마스크 (mask.png)")
        self.panels["over_aligned"].show_image(
            draw_tpfp(aligned, result),
            f"맞은 후보 {result.get('tp', 0)} · 헛후보 {result.get('fp', 0)} · 놓친 정답 {result.get('fn', 0)}")
        self.info.setHtml(self.describe_candidates(record, result, folder.parent.name))

    def describe_candidates(self, record, result, source):
        status = record["status"]
        missed = [g for g in result.get("gt", []) if g["matched_candidate"] is None]
        lines = [f"<h3>{record['id']} · 정합 <span style='color:{STATUS_COLOR[status]}'>{STATUS_KO[status]}</span></h3>",
                 f"<p>결과 폴더: {source}</p>"]
        rows = [("정답 결함", result.get("gt_count", "-")), ("후보", result.get("candidate_count", "-")),
                ("TP (맞게 찾음)", result.get("tp", "-")), ("FP (헛후보)", result.get("fp", "-")),
                ("FN (놓침)", result.get("fn", "-")),
                ("Recall", f"{result['recall'] * 100:.1f}%" if result.get("recall") is not None else "-"),
                ("Precision", f"{result['precision'] * 100:.1f}%" if result.get("precision") is not None else "-")]
        table = "".join(f"<tr><td style='padding-right:12px'>{k}</td><td>{v}</td></tr>" for k, v in rows)
        lines.append(f"<table>{table}</table>")
        if missed:
            items = "".join(f"<li>{g['class']} {g['box']}</li>" for g in missed)
            lines.append(f"<p><b>놓친 결함</b><ul>{items}</ul></p>")
        false = [c for c in result.get("candidates", []) if c["matched_gt"] is None]
        if false:
            kinds = {"extra": "구리 남음", "missing": "구리 빠짐"}
            items = "".join(f"<li>{kinds.get(c['polarity'], c['polarity'])} · 면적 {c['area']}px · "
                            f"위치 {c.get('box_tight', c['box'])}</li>"
                            for c in sorted(false, key=lambda c: -c["area"])[:20])
            more = f"<br>... 외 {len(false) - 20}개" if len(false) > 20 else ""
            lines.append(f"<p><b>헛후보 (면적 큰 순, 최대 20개)</b><ul>{items}</ul>{more}</p>")
        if status != "ok":
            lines.append("<p style='color:#92400e'>정합이 통과가 아니라 원본 test를 그대로 비교했다. "
                         "헛후보가 많다면 정합 확인 보기에서 통과로 분류할지 검토한다.</p>")
        return "".join(lines)

    def describe(self, record):
        status = record["status"]
        lines = [f"<h3>{record['id']} · <span style='color:{STATUS_COLOR[status]}'>{STATUS_KO[status]}</span></h3>",
                 f"<p><b>{'실패 이유' if status == 'failed' else '판정 이유'}</b><br>{explain(record)}</p>"]
        rows = [("자동 판정", STATUS_KO[record.get("auto_status", status)]),
                ("aligned.png", "정합 적용" if record.get("applied") == "similarity" else "원본 test 그대로"),
                ("흰 바탕 비율", f"{record['white_ratio']:.2f}% (99.7% 이상이면 정합 생략)" if "white_ratio" in record else "-"),
                ("특징점 (test / temp)", f"{record.get('keypoints_warped', '-')} / {record.get('keypoints_reference', '-')}"),
                ("짝 (매칭)", record.get("matches", "-")),
                ("내점", f"{record.get('inliers', '-')} (기준 10 이상)"),
                ("내점 비율", f"{record['inlier_ratio'] * 100:.1f}%" if "inlier_ratio" in record else "-"),
                ("내점 분포 범위", f"{record['inlier_coverage'] * 100:.1f}% (기준 10% 이상)" if "inlier_coverage" in record else "-")]
        p = record.get("params")
        if p:
            rows += [("모서리 최대 이동", f"{p['max_corner_shift_px']:.2f}px (한도 20px)"),
                     ("중심 이동", f"{p['center_shift_px']:.2f}px"),
                     ("회전", f"{p['angle_deg']:.3f}°"), ("크기", f"{p['scale']:.4f}")]
        if "review" in (status, record.get("auto_status")):
            lines.append("<p style='color:#92400e'>확인 방법: 아래 두 겹쳐 보기를 비교한다. "
                         "정합 결과 쪽 색 띠가 원본보다 적으면 <b>통과</b>, 더 많거나 영상이 비틀렸으면 <b>실패</b>.</p>")
        table = "".join(f"<tr><td style='padding-right:12px'>{k}</td><td>{v}</td></tr>" for k, v in rows)
        return "".join(lines) + f"<table>{table}</table>"

    # ---------------------------------------------------------- 분류
    def decide(self, decision):
        pid = self.current_id()
        if pid is None:
            return
        button = self.pass_button if decision == "pass" else self.fail_button
        if not button.isEnabled():
            return
        row = self.list.currentRow()
        try:
            self.store.decide(pid, decision, self.note.text().strip())
        except (OSError, cv2.error) as exc:
            QMessageBox.warning(self, "저장 실패", str(exc))
            return
        self.refresh_list(keep=row)

    def revert(self):
        pid = self.current_id()
        if pid is None or not self.revert_button.isEnabled():
            return
        row = self.list.currentRow()
        self.store.revert(pid)
        self.refresh_list(keep=row)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.show_current()


def main():
    parser = argparse.ArgumentParser(description="PCBData 정합 결과 검토 도구")
    parser.add_argument("--aligned", type=Path, default=DEFAULT_ALIGNED, help="2-2_align_pcbdata.py 결과 폴더")
    parser.add_argument("--candidates", type=Path, nargs="*", default=DEFAULT_CANDIDATES,
                        help="2-1_diff_candidates.py 결과 폴더들 (앞에서부터 찾음)")
    args = parser.parse_args()
    app = QApplication(sys.argv)
    window = ReviewWindow(Store(args.aligned, args.candidates))
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
