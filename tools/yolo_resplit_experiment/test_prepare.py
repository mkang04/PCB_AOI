import importlib.util
from pathlib import Path
import unittest
import tempfile

from PIL import Image
import numpy as np

spec = importlib.util.spec_from_file_location("resplit_prepare", Path(__file__).with_name("1_prepare.py"))
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)
from group_split import assign_splits


class SplitTest(unittest.TestCase):
    def test_ratios_reproducibility_and_duplicate_isolation(self):
        records = [dict(id=str(i), group="g", pixel_hash=str(i)) for i in range(100)]
        first = assign_splits(records, 42)
        self.assertEqual(prepare.Counter(first.values()), dict(train=70, val=15, test=15))
        self.assertEqual(first, assign_splits(list(reversed(records)), 42))
        records.append(dict(id="duplicate", group="g", pixel_hash="0"))
        assigned = assign_splits(records, 42)
        self.assertEqual(assigned["0"], assigned["duplicate"])
        self.assertEqual(set(assigned), {r["id"] for r in records})
        with self.assertRaises(ValueError):
            assign_splits(records[:2], 42)

    def test_prepare_preserves_source_and_writes_valid_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            originals = root / "PCBData"
            originals.mkdir()
            (source / "images").mkdir()
            (source / "labels").mkdir()
            aligned = root / 'registration'
            rows = []
            listing = []
            for i in range(20):
                image, label = f"{i}.png", f"{i}.txt"
                Image.new("L", (640, 640), i).save(source / "images" / image)
                (originals / label).write_text("10 10 20 20 1\n", encoding="utf-8")
                listing.append(f"g/{i}.jpg {label}\n")
                split = 'train' if i < 14 else ('val' if i < 17 else 'test')
                rows.append(dict(id=str(i), group='g', split=split))
                prepare.write_json(source / "labels" / f"{i}.json", dict(id=str(i), split=split,
                    src_label=label, out_image=image, size=[640,640],
                    H=[[1,0,100],[0,1,100],[0,0,1]], H_direction="test_to_warped"))
                folder = aligned/'ok'/str(i)
                folder.mkdir(parents=True)
                prepare.write_json(folder/'diagnosis.json', dict(id=str(i), status='ok',
                    H=[[1,0,-5],[0,1,-7],[0,0,1]], H_direction='warped_to_reference',
                    moving_path=str(source/'images'/image)))
            prepare.write_csv(source/'split_list.csv', rows)
            (originals / "trainval.txt").write_text(''.join(listing), encoding="utf-8")
            (originals / "test.txt").write_text('', encoding="utf-8")
            before = {str(p): prepare.file_hash(p) for p in root.rglob('*') if p.is_file()}
            destination, reports = prepare.prepare(source, root / "new", root / "reports", [aligned], originals)
            result = prepare.load_manifest(destination/'warped_inverse_H')
            aligned_result = prepare.load_manifest(destination/'aligned_H')
            self.assertEqual(result["counts"], dict(train=14, val=3, test=3))
            self.assertTrue((reports / "group_counts.csv").is_file())
            self.assertEqual(result['records'][0]['truth'][0]['bbox'], [15,17,25,27])
            self.assertEqual(aligned_result['records'][0]['truth'][0]['bbox'], [10,10,20,20])
            self.assertEqual(aligned_result['coordinate_space'], 'aligned_xyxy')
            self.assertEqual(result['split_hash'], aligned_result['split_hash'])
            from detection_experiment import prediction_bundle
            self.assertEqual(prediction_bundle(aligned_result,'yolo',[],{})['coordinate_space'], 'aligned_xyxy')
            self.assertEqual(prepare.file_hash(destination/'warped_inverse_H'/result['records'][0]['image']),
                             prepare.file_hash(source/'images/0.png'))
            actual = prepare.cv2.imdecode(np.fromfile(destination/'aligned_H'/aligned_result['records'][0]['image'],dtype=np.uint8),0)
            expected_image = prepare.cv2.warpPerspective(np.zeros((640,640),np.uint8),
                                np.array([[1,0,-5],[0,1,-7],[0,0,1]],dtype=float), (640,640),borderValue=255)
            np.testing.assert_array_equal(actual, expected_image)
            self.assertEqual({r['id']: r['split'] for r in result['records']}, {r['id']: r['split'] for r in rows})
            self.assertEqual(before, {p: prepare.file_hash(Path(p)) for p in before})
            with self.assertRaises(FileExistsError):
                prepare.prepare(source, destination, root / "reports", [aligned], originals)
            manual_path = aligned/'ok/0/manual_alignment.json'
            prepare.write_json(manual_path, dict(id='0', method='manual_rigid', H=[[1,0,-9],[0,1,-2],[0,0,1]], H_direction='warped_to_reference'))
            loaded = prepare.load_alignments([aligned])
            self.assertEqual(loaded['0']['method'], 'manual')
            self.assertEqual(loaded['0']['H'][0,2], -9)
            manual_dataset, _ = prepare.prepare(source, root/'manual_new', root/'reports', [aligned], originals)
            manual_result = prepare.load_manifest(manual_dataset/'warped_inverse_H')
            self.assertEqual(manual_result['records'][0]['truth'][0]['bbox'], [19,12,29,22])
            self.assertEqual(manual_result['records'][0]['alignment']['method'], 'manual')
            with self.assertRaisesRegex(ValueError, '동일 ID'):
                prepare.load_alignments([aligned, aligned])
            prepare.write_csv(aligned/'manual_reviews.csv', [dict(id='0', status='ok', judgment='정합 불량')])
            with self.assertRaisesRegex(ValueError, '승인'):
                prepare.prepare(source, root/'blocked', root/'reports', [aligned], originals)
            self.assertFalse((root/'blocked').exists())

    def test_corner_roundtrip_avoids_box_inflation_and_clips_visible_region(self):
        forward = np.eye(3)
        forward[:2] = prepare.cv2.getRotationMatrix2D((320,320),30,1)
        boxes = prepare.label_boxes([100,100,120,120],np.linalg.inv(forward),forward,640,640)
        np.testing.assert_allclose(boxes[1],[100,100,120,120],atol=3e-5)
        forward = np.array([[1,0,-5],[0,1,-7],[0,0,1]],dtype=float)
        boxes = prepare.label_boxes([630,630,640,640],np.linalg.inv(forward),forward,640,640)
        np.testing.assert_allclose(boxes[0],[635,637,640,640])
        np.testing.assert_allclose(boxes[1],[630,630,635,633])


if __name__ == "__main__":
    unittest.main()
