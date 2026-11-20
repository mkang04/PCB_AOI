"""Run: python -m unittest discover -s tools -p test_manual_alignment.py"""

import csv
import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtTest import QTest

manual = importlib.import_module("3-2-2_manual_alignment")
review = importlib.import_module("3-2-1_akaze_review_ui")


class ManualAlignmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        review.configure_font(cls.app)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        image = np.full((640, 640), 255, np.uint8)
        for x in range(60, 600, 70):
            cv2.rectangle(image, (x, 60), (x+15, 560), 30, -1)
        cv2.putText(image, 'PCB TEMPLATE', (100, 330), cv2.FONT_HERSHEY_SIMPLEX, 1, 90, 2)
        cv2.imencode('.png', image)[1].tofile(self.root / 'temp.png')
        moving = cv2.warpPerspective(image, manual.rigid_matrix(640, 640, 12, -8, 3), (640,640), borderValue=255)
        cv2.imencode('.png', moving)[1].tofile(self.root / 'test.png')
        for status in ('ok', 'failed', 'review'):
            folder = self.root / status / status
            folder.mkdir(parents=True)
            record = dict(id=status, status=status, H=np.eye(3).tolist() if status == 'ok' else None,
                          H_direction='warped_to_reference', moving_path=str(self.root/'test.png'),
                          reference_path=str(self.root/'temp.png'))
            (folder/'diagnosis.json').write_text(json.dumps(record), encoding='utf-8')
        self.window = review.ReviewWindow(self.root)

    def tearDown(self):
        self.window.editor.dirty = False
        self.window.dirty = False
        self.window.close()
        self.temporary.cleanup()

    def select(self, status):
        for index in range(self.window.items.count()):
            if self.window.items.item(index).data(review.Qt.UserRole)['status'] == status:
                self.window.items.setCurrentRow(index)
                return
        self.fail('Missing status ' + status)

    def test_defaults_and_override_persist(self):
        self.assertEqual(self.window.items.count(), 3)
        self.select('ok')
        self.assertEqual(self.window.judgment.currentData(), '정합 양호')
        self.assertEqual(self.window.saved['ok:ok']['review_origin'], 'auto_ok_default')
        self.window.judgment.setCurrentIndex(self.window.judgment.findData('정합 불량'))
        self.assertTrue(self.window.save_current())
        self.window.load_root(self.root)
        self.select('ok')
        self.assertEqual(self.window.judgment.currentData(), '정합 불량')
        with (self.root/'manual_reviews.csv').open(encoding='utf-8-sig', newline='') as f:
            row = next(csv.DictReader(f))
        self.assertEqual(row['judgment'], '정합 불량')
        self.assertEqual(row['review_origin'], 'human')

    def test_editor_save_reload_and_cancel_navigation(self):
        self.select('failed')
        diagnosis = self.root/'failed/failed/diagnosis.json'
        original = diagnosis.read_bytes()
        self.window.show()
        self.window.edit_toggle.setChecked(True)
        self.assertEqual(self.window.stack.currentIndex(), 1)
        editor = self.window.editor
        editor.spins[0].setValue(-12.3)
        editor.spins[1].setValue(8.4)
        editor.angle.setValue(-3.2)
        self.assertEqual(editor.sliders[0].value(), -123)
        self.assertEqual(editor.dial.value(), -32)
        self.assertTrue(editor.save())
        saved = json.loads(editor.path.read_text(encoding='utf-8'))
        self.assertEqual(saved['H_direction'], 'warped_to_reference')
        np.testing.assert_allclose(saved['H'], manual.rigid_matrix(640,640,-12.3,8.4,-3.2))
        self.assertEqual(diagnosis.read_bytes(), original)
        self.assertEqual(self.window.judgment.currentData(), '미검토')
        self.window.edit_toggle.setChecked(False)
        self.window.edit_toggle.setChecked(True)
        self.assertAlmostEqual(editor.spins[0].value(), -12.3)
        editor.spins[0].setValue(20)
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.Cancel):
            self.select('ok')
        self.assertEqual(self.window.current['status'], 'failed')
        self.assertEqual(editor.spins[0].value(), 20)
        with patch.object(manual, 'save_alignment', side_effect=OSError('read-only')), patch.object(QMessageBox, 'warning'):
            self.assertFalse(editor.save())
        self.assertTrue(editor.dirty)
        self.assertEqual(json.loads(editor.path.read_text(encoding='utf-8')), saved)
        editor.dirty = False
        self.app.processEvents()
        if os.environ.get('PCB_MANUAL_PREVIEW'):
            self.window.grab().save(os.environ['PCB_MANUAL_PREVIEW'])

    def test_geometry_and_invalid_H(self):
        matrix = manual.rigid_matrix(640,640,12,-8,30)
        np.testing.assert_allclose(manual.rigid_parameters(matrix,640,640), [12,-8,30], atol=1e-10)
        np.testing.assert_allclose((matrix @ [320,320,1])[:2], [332,312])
        with self.assertRaises(ValueError):
            manual.rigid_parameters(np.zeros((3,3)),640,640)

    def test_mode_specific_shortcuts_and_text_input(self):
        self.select('failed')
        self.window.show()
        self.window.activateWindow()
        self.window.view.setFocus()
        self.app.processEvents()
        QTest.keyClick(self.window.view, review.Qt.Key_F)
        self.assertEqual(self.window.stack.currentIndex(), 1)
        self.assertEqual(self.window.edit_toggle.text(), '검토 모드로 돌아가기')
        editor = self.window.editor
        editor.overlay.setFocus()
        for key in (review.Qt.Key_D, review.Qt.Key_W, review.Qt.Key_Q):
            QTest.keyClick(editor.overlay, key)
        self.assertEqual([s.value() for s in editor.spins], [1, -1])
        self.assertEqual(editor.angle.value(), .1)
        self.assertEqual(editor.sliders[0].value(), 10)
        self.assertEqual(editor.dial.value(), 1)
        self.assertEqual(self.window.judgment.currentData(), '미검토')
        QTest.keyClick(editor.overlay, review.Qt.Key_F)
        self.assertTrue(editor.path.is_file())
        self.assertFalse(editor.dirty)
        self.assertEqual(self.window.stack.currentIndex(), 1)
        self.window.search.setFocus()
        QTest.keyClick(self.window.search, review.Qt.Key_A)
        self.assertEqual(editor.spins[0].value(), 1)
        self.window.search.clear()
        self.window.edit_toggle.setChecked(False)
        self.assertEqual(self.window.stack.currentIndex(), 0)


if __name__ == '__main__':
    unittest.main()
