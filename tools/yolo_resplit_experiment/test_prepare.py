import importlib.util
from pathlib import Path
import unittest
import tempfile

from PIL import Image

spec = importlib.util.spec_from_file_location("resplit_prepare", Path(__file__).with_name("1_prepare.py"))
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class SplitTest(unittest.TestCase):
    def test_ratios_reproducibility_and_duplicate_isolation(self):
        records = [dict(id=str(i), group="g", pixel_hash=str(i)) for i in range(100)]
        first = prepare.assign_splits(records, 42)
        self.assertEqual(prepare.Counter(first.values()), dict(train=70, val=15, test=15))
        self.assertEqual(first, prepare.assign_splits(list(reversed(records)), 42))
        records.append(dict(id="duplicate", group="g", pixel_hash="0"))
        assigned = prepare.assign_splits(records, 42)
        self.assertEqual(assigned["0"], assigned["duplicate"])
        self.assertEqual(set(assigned), {r["id"] for r in records})
        with self.assertRaises(ValueError):
            prepare.assign_splits(records[:2], 42)

    def test_prepare_preserves_source_and_writes_valid_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            originals = root / "PCBData"
            originals.mkdir()
            (source / "images").mkdir()
            (source / "labels").mkdir()
            listing = []
            for i in range(20):
                image, label = f"{i}.png", f"{i}.txt"
                Image.new("L", (640, 640), i).save(source / "images" / image)
                (originals / label).write_text("10 10 20 20 1\n", encoding="utf-8")
                listing.append(f"g/{i}.jpg {label}\n")
                prepare.write_json(source / "labels" / f"{i}.json", dict(id=str(i), split="trainval",
                    src_label=label, out_image=image, size=[640,640],
                    H=[[1,0,5],[0,1,7],[0,0,1]], H_direction="test_to_warped"))
            (originals / "trainval.txt").write_text(''.join(listing), encoding="utf-8")
            (originals / "test.txt").write_text('', encoding="utf-8")
            before = {str(p): prepare.file_hash(p) for p in root.rglob('*') if p.is_file()}
            destination, reports = prepare.prepare(source, root / "new", root / "reports", 42, originals)
            result = prepare.load_manifest(destination)
            self.assertEqual(result["counts"], dict(train=14, val=3, test=3))
            self.assertTrue((reports / "group_counts.csv").is_file())
            self.assertEqual(result['records'][0]['truth'][0]['bbox'], [15,17,25,27])
            self.assertEqual(before, {p: prepare.file_hash(Path(p)) for p in before})
            with self.assertRaises(FileExistsError):
                prepare.prepare(source, destination, root / "reports", 42, originals)


if __name__ == "__main__":
    unittest.main()
