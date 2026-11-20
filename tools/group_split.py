"""그룹별 70/15/15 분할. 동일 픽셀 이미지 묶음은 나누지 않는다."""

from collections import defaultdict
import random

SPLITS = ("train", "val", "test")
RATIOS = (.70, .15, .15)


def assign_splits(records, seed):
    groups = defaultdict(lambda: defaultdict(list))
    for record in sorted(records, key=lambda r: r["id"]):
        groups[record["group"]][record["pixel_hash"]].append(record)
    rng = random.Random(seed)
    assignments = {}
    for group in sorted(groups):
        blocks = list(groups[group].values())
        if len(blocks) < 3:
            raise ValueError(f"각 split에 배치하려면 서로 다른 이미지가 3장 이상 필요합니다 {group}")
        total = sum(map(len, blocks))
        exact = [total * ratio for ratio in RATIOS]
        targets = [int(value) for value in exact]
        for index in sorted(range(3), key=lambda i: (-(exact[i] - targets[i]), i))[:total-sum(targets)]:
            targets[index] += 1
        rng.shuffle(blocks)
        blocks.sort(key=len, reverse=True)
        counts = [0, 0, 0]
        for block in blocks:
            index = max(range(3), key=lambda i: targets[i] - counts[i])
            for record in block:
                assignments[record["id"]] = SPLITS[index]
            counts[index] += len(block)
        if not all(counts):
            raise ValueError(f"중복 이미지를 유지하면서 모든 split에 배치할 수 없습니다 {group}")
    return assignments
