"""3-2-1의 '수동 정합 화면'에서 사용하는 평행이동·회전 편집기.

검사 입력 -> 기준 _temp 방향의 H를 각 진단 폴더의 manual_alignment.json에 저장한다.
자동 diagnosis.json과 승인 CSV는 별도로 유지한다. 배율은 1, 회전 중심은 검사 이미지 중심이다.
"""

from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QSlider, QDial, QDoubleSpinBox, QMessageBox)


def rigid_matrix(width, height, x, y, angle):
    matrix = np.eye(3)
    matrix[:2] = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    matrix[:2, 2] += [x, y]
    return matrix


def rigid_parameters(matrix, width, height):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
        raise ValueError("유효하지 않은 H입니다")
    center = np.array([width / 2, height / 2, 1.])
    mapped = matrix @ center
    if abs(mapped[2]) < 1e-10:
        raise ValueError("이미지 중심을 변환할 수 없습니다")
    offset = mapped[:2] / mapped[2] - center[:2]
    angle = np.degrees(np.arctan2(matrix[0, 1], matrix[0, 0]))
    return float(offset[0]), float(offset[1]), float(angle)


def save_alignment(path, record, moving_shape, reference_shape, x, y, angle):
    matrix = rigid_matrix(moving_shape[1], moving_shape[0], x, y, angle)
    data = dict(schema_version=1, id=record["id"], H=matrix.tolist(),
                H_direction="warped_to_reference", method="manual_rigid",
                parameters=dict(x=x, y=y, angle_deg=angle, scale=1.),
                moving_path=record["moving_path"], reference_path=record["reference_path"],
                moving_size=[moving_shape[1], moving_shape[0]],
                reference_size=[reference_shape[1], reference_shape[0]],
                diagnosis_path=str(record["folder"] / "diagnosis.json"),
                updated_at=datetime.now().astimezone().isoformat())
    path = Path(path)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
    return data


class ManualAlignment(QWidget):
    saved = Signal()

    def __init__(self, view_factory, parent=None):
        super().__init__(parent)
        self.record = None
        self.dirty = False
        self.loading = False
        layout = QVBoxLayout(self)
        self.message = QLabel("수동 정합: X는 오른쪽 +, Y는 아래쪽 +, 회전은 반시계 방향 +")
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        images = QHBoxLayout()
        layout.addLayout(images, 1)
        overlay = QVBoxLayout()
        overlay.addWidget(QLabel("오버레이: 초록=_temp · 자홍=정합한 _test (일치하면 회색)"))
        self.overlay = view_factory()
        overlay.addWidget(self.overlay, 1)
        images.addLayout(overlay, 2)
        comparison = QVBoxLayout()
        self.reference_view, self.moving_view = view_factory(), view_factory()
        comparison.addWidget(QLabel("기준 _temp"))
        comparison.addWidget(self.reference_view, 1)
        comparison.addWidget(QLabel("조정 전 틀어진 _test"))
        comparison.addWidget(self.moving_view, 1)
        images.addLayout(comparison, 1)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        translations = QGridLayout()
        controls.addLayout(translations, 2)
        self.sliders, self.spins = [], []
        for row, name in enumerate(("X 이동 (px)", "Y 이동 (px)")):
            slider = QSlider(Qt.Horizontal)
            spin = QDoubleSpinBox()
            spin.setDecimals(1)
            spin.setSingleStep(.1)
            slider.valueChanged.connect(lambda value, s=spin: s.setValue(value / 10))
            spin.valueChanged.connect(lambda value, s=slider: s.setValue(round(value * 10)))
            spin.valueChanged.connect(self.changed)
            translations.addWidget(QLabel(name), row, 0)
            translations.addWidget(slider, row, 1)
            translations.addWidget(spin, row, 2)
            self.sliders.append(slider)
            self.spins.append(spin)
        rotation = QVBoxLayout()
        controls.addLayout(rotation, 1)
        rotation.addWidget(QLabel("회전 (°)"))
        self.dial = QDial()
        self.dial.setRange(-1800, 1800)
        self.dial.setNotchesVisible(True)
        self.dial.setWrapping(False)
        self.dial.setMinimumSize(100, 100)
        self.angle = QDoubleSpinBox()
        self.angle.setRange(-180, 180)
        self.angle.setDecimals(1)
        self.angle.setSingleStep(.1)
        self.dial.valueChanged.connect(lambda value: self.angle.setValue(value / 10))
        self.angle.valueChanged.connect(lambda value: self.dial.setValue(round(value * 10)))
        self.angle.valueChanged.connect(self.changed)
        rotation.addWidget(self.dial)
        rotation.addWidget(self.angle)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        for title, action in (("원본 위치로 초기화", self.reset), ("자동 H의 회전·이동 불러오기", self.use_automatic),
                              ("화면 맞춤", self.fit_views), ("수동 H 저장", self.save)):
            button = QPushButton(title)
            button.clicked.connect(action)
            actions.addWidget(button)

    def set_values(self, x, y, angle):
        for spin, value in zip((*self.spins, self.angle), (x, y, angle)):
            if not spin.minimum() <= value <= spin.maximum():
                raise ValueError("저장된 이동·회전 값이 조절 범위를 벗어납니다")
        self.loading = True
        try:
            for spin, value in zip((*self.spins, self.angle), (x, y, angle)):
                spin.setValue(value)
        finally:
            self.loading = False
        self.render()

    def load(self, record, moving, reference):
        self.record, self.moving, self.reference = record, moving, reference
        self.dirty = False
        self.path = record["folder"] / "manual_alignment.json"
        self.loading = True
        for slider, spin, limit in zip(self.sliders, self.spins, (max(moving.shape[1], reference.shape[1]), max(moving.shape[0], reference.shape[0]))):
            slider.setRange(-limit * 10, limit * 10)
            spin.setRange(-limit, limit)
        self.loading = False
        values = (0., 0., 0.)
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if (data["id"] != record["id"] or data["H_direction"] != "warped_to_reference"
                    or data["method"] != "manual_rigid"
                    or data["moving_size"] != [moving.shape[1], moving.shape[0]]
                    or data["reference_size"] != [reference.shape[1], reference.shape[0]]):
                raise ValueError("저장된 수동 정합의 이미지·변환 정보가 다릅니다")
            p = data["parameters"]
            values = (p["x"], p["y"], p["angle_deg"])
            if not np.allclose(data["H"], rigid_matrix(moving.shape[1], moving.shape[0], *values)):
                raise ValueError("저장된 수동 H와 조절 값이 다릅니다")
        self.set_values(*values)
        self.reference_view.display(reference)
        self.moving_view.display(moving)
        self.dirty = False
        self.message.setText("회전·이동만 조정합니다 (배율 1 고정). X 오른쪽 + / Y 아래쪽 + / 회전 반시계 +. H 저장과 정상 판정은 별개입니다.")

    def changed(self, *_):
        if self.record and not self.loading:
            self.dirty = True
            self.render()

    def render(self):
        if not self.record:
            return
        matrix = rigid_matrix(self.moving.shape[1], self.moving.shape[0],
                              self.spins[0].value(), self.spins[1].value(), self.angle.value())
        aligned = cv2.warpPerspective(self.moving, matrix,
                                     (self.reference.shape[1], self.reference.shape[0]), borderValue=255)
        array = cv2.merge([aligned, self.reference, aligned])
        transform = self.overlay.transform()
        center = self.overlay.mapToScene(self.overlay.viewport().rect().center())
        first = not self.overlay.scene().items()
        self.overlay.display(array)
        if not first:
            self.overlay.setTransform(transform)
            self.overlay.centerOn(center)

    def fit_views(self):
        for view in (self.overlay, self.reference_view, self.moving_view):
            view.fit()

    def reset(self):
        if self.record:
            self.set_values(0, 0, 0)
            self.dirty = True

    def use_automatic(self):
        if not self.record:
            return
        try:
            self.set_values(*rigid_parameters(self.record.get("H"), self.moving.shape[1], self.moving.shape[0]))
            self.dirty = True
            self.message.setText("자동 H에서 회전·중심 이동만 가져왔습니다. 배율·원근·국소 보정은 적용하지 않습니다. 오버레이를 확인하세요.")
        except (ValueError, TypeError, cv2.error) as exc:
            QMessageBox.warning(self, "자동 H 불러오기 실패", str(exc))

    def save(self):
        if not self.record:
            return True
        try:
            save_alignment(self.path, self.record, self.moving.shape, self.reference.shape,
                           self.spins[0].value(), self.spins[1].value(), self.angle.value())
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.warning(self, "수동 H 저장 실패", str(exc))
            return False
        self.dirty = False
        self.message.setText(f"수동 H 저장 완료: {self.path} · 정상/불량 판정은 오른쪽에서 별도로 저장하세요.")
        self.saved.emit()
        return True

    def finish_edit(self):
        if not self.dirty:
            return True
        answer = QMessageBox.question(self, "수동 정합 변경", "조정한 H를 저장할까요?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if answer == QMessageBox.Cancel:
            return False
        if answer == QMessageBox.Save:
            return self.save()
        self.dirty = False
        return True
