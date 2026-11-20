import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
import sys

import numpy as np

from group_split import assign_splits
warp = importlib.import_module('0-1_make_warped')


class WarpedSplitTest(unittest.TestCase):
    def test_group_ratios_determinism_and_duplicate_isolation(self):
        records = [dict(id=str(i), group='g', pixel_hash=str(i)) for i in range(100)]
        first = assign_splits(records, 42)
        from collections import Counter
        self.assertEqual(Counter(first.values()), dict(train=70, val=15, test=15))
        self.assertEqual(first, assign_splits(list(reversed(records)), 42))
        records.append(dict(id='duplicate', group='g', pixel_hash='0'))
        result = assign_splits(records, 42)
        self.assertEqual(result['0'], result['duplicate'])

    def test_generator_saves_split_and_protects_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'PCBData'
            (raw/'group').mkdir(parents=True)
            listing = []
            for i in range(20):
                for suffix in ('test','temp'):
                    warp.imwrite(raw/'group'/f'{i}_{suffix}.jpg', np.full((64,64), i, np.uint8))
                (raw/'group'/f'{i}.txt').write_text('10 10 20 20 1\n', encoding='utf-8')
                listing.append(f'group/{i}.jpg group/{i}.txt\n')
            (raw/'trainval.txt').write_text(''.join(listing), encoding='utf-8')
            (raw/'test.txt').write_text('', encoding='utf-8')
            output = root/'warped'
            args = ['warp','--data',str(raw),'--out',str(output)]
            with patch.object(sys, 'argv', args):
                warp.main()
                with self.assertRaises(FileExistsError):
                    warp.main()
            summary = json.loads((output/'split_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['counts'], dict(train=14,val=3,test=3))
            for split in ('train','val','test'):
                self.assertEqual(len(warp.read_list(output/f'{split}.txt')), summary['counts'][split])
            metadata = json.loads((output/'labels/0.json').read_text(encoding='utf-8'))
            self.assertIn(metadata['split'], ('train','val','test'))
            self.assertEqual(metadata['params']['scale'], 1)
            self.assertEqual(metadata['params']['tx'], 0)
            self.assertEqual(metadata['params']['ty'], 0)
            self.assertEqual(metadata['ranges']['max_persp_px'], 0)


if __name__ == '__main__':
    unittest.main()
