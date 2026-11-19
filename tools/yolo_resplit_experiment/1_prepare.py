"""1단계: warped_persp0와 원본 라벨에서 그룹별 70/15/15 YOLO 데이터셋을 만듭니다."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detection_experiment import (CLASS_NAMES, ROOT, digest, file_hash, load_manifest,
                                  read_json, read_yolo, transform_box, write_json)
from run_paths import create_run_directory

SPLITS = ("train", "val", "test")
RATIOS = (.70, .15, .15)
conversion = importlib.import_module("4-0_deeppcb_to_yolo")


def assign_splits(records, seed):
    """동일 이미지는 같은 split에 묶고 그룹별 목표 장수에 맞춘다."""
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


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(source, destination, reports, seed, originals=conversion.DEFAULT_SRC):
    source, destination, reports = (Path(p).resolve() for p in (source, destination, reports))
    if destination.exists():
        raise FileExistsError(f"기존 데이터를 덮어쓰지 않습니다. 새 출력 경로를 지정하세요 {destination}")
    if destination.is_relative_to(source) or reports.is_relative_to(source) or reports.is_relative_to(destination):
        raise ValueError("입력 데이터·출력 데이터·보고서는 별도 폴더를 지정하세요")
    originals = Path(originals).resolve()
    items = conversion.read_list(originals / "trainval.txt") + conversion.read_list(originals / "test.txt")
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("원본 목록에 중복 ID가 있습니다")
    records, dropped = [], []
    pixel_groups = {}
    for item in sorted(items, key=lambda r: r["id"]):
        meta = read_json(source / "labels" / f"{item['id']}.json")
        if meta["id"] != item["id"] or meta["H_direction"] != "test_to_warped" or meta["src_label"] != item["label"]:
            raise ValueError(f"원본과 warp 메타데이터가 다릅니다 {item['id']}")
        image_path = source / "images" / meta["out_image"]
        label_path = originals / item["label"]
        if not image_path.resolve().is_relative_to(source) or not label_path.resolve().is_relative_to(originals):
            raise ValueError(f"입력 폴더 밖을 가리키는 경로입니다 {item['id']}")
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"이미지를 읽지 못했습니다 {image_path}")
        height, width = image.shape
        if meta["size"] != [width, height] or (width, height) != (640, 640):
            raise ValueError(f"이미지 크기가 다릅니다 {item['id']}")
        conversion.convert_label(label_path)
        source_lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        lines = []
        for index, line in enumerate(source_lines):
            x1, y1, x2, y2, cls = map(int, re.split(r"[,\s]+", line.strip()))
            bbox = transform_box([x1, y1, x2, y2], meta["H"], width, height)
            if bbox is None:
                dropped.append(dict(id=item["id"], index=index, reason="clipped_zero_area"))
                continue
            x1, y1, x2, y2 = bbox
            lines.append(f"{cls-1} {(x1+x2)/2/width:.10f} {(y1+y2)/2/height:.10f} {(x2-x1)/width:.10f} {(y2-y1)/height:.10f}")
        record = dict(id=item["id"], group=item["group"], split=meta["split"],
                      image=str(image_path.relative_to(source)), width=width, height=height,
                      H=meta["H"], yolo_lines=lines)
        pixel_hash = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        if pixel_hash in pixel_groups and pixel_groups[pixel_hash] != record["group"]:
            raise ValueError("그룹 사이 동일 이미지가 있습니다. 그룹 정보를 확인하세요")
        pixel_groups[pixel_hash] = record["group"]
        # shortcut: 입력은 원본당 변형 1장, 여러 변형을 추가하면 원본 ID로도 묶어야 한다.
        record["pixel_hash"] = pixel_hash
        records.append(record)
    assignments = assign_splits(records, seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="resplit_", dir=destination.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        split_rows, duplicates = [], defaultdict(list)
        group_counts, class_counts = Counter(), Counter()
        for record in sorted(records, key=lambda r: r["id"]):
            old_split = record["split"]
            split = assignments[record["id"]]
            for kind, key, suffix in (("images", "image", ".png"), ("labels", "label", ".txt")):
                relative = f"{split}/{kind}/{record['id']}{suffix}"
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ValueError(f"출력 파일명이 중복됩니다 {relative}")
                if key == "image":
                    shutil.copyfile(source / record[key], target)
                else:
                    lines = record.pop("yolo_lines")
                    target.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding="utf-8")
                record[key] = relative
                record[key + "_sha256"] = file_hash(target)
            record["truth"] = read_yolo(stage / record["label"], record["width"], record["height"])
            record["split"] = split
            duplicates[record.pop("pixel_hash")].append(dict(id=record["id"], split=split))
            group_counts[record["group"], split] += 1
            class_counts.update((split, b["class_id"]) for b in record["truth"])
            split_rows.append(dict(id=record["id"], group=record["group"], previous_split=old_split,
                                   split=split, boxes=len(record["truth"])))
        records.sort(key=lambda r: r["id"])
        counts = Counter(r["split"] for r in records)
        yaml = "train: train/images\nval: val/images\ntest: test/images\nnc: 6\nnames:\n"
        yaml += ''.join(f"  {i}: {name}\n" for i, name in enumerate(CLASS_NAMES))
        (stage / "data.yaml").write_text(yaml, encoding="utf-8")
        for split in SPLITS:
            (stage / f"{split}_ids.txt").write_text(''.join(r["id"] + '\n' for r in records if r["split"] == split), encoding="utf-8")
        write_csv(stage / "split_list.csv", split_rows)
        result = dict(schema_version=1, coordinate_space="warped_xyxy", class_names=CLASS_NAMES,
                      records=records, counts=dict(counts), dropped_boxes=dropped,
                      dataset_hash=digest(records), split_hash=digest(sorted(assignments.items())),
                      data_yaml_sha256=file_hash(stage / "data.yaml"),
                      source_split_sha256=file_hash(stage / "split_list.csv"),
                      duplicate_images=[items for items in duplicates.values() if len(items) > 1],
                      resplit=dict(seed=seed, ratios=dict(zip(SPLITS, RATIOS)), source=str(source),
                                   originals=str(originals), protocol="within-group resplit"))
        write_json(stage / "manifest.json", result)
        load_manifest(stage)
        assert len(records) == len(items)
        assert all(len({r["split"] for r in items}) == 1 for items in duplicates.values())
        stage.rename(destination)
    output, started = create_run_directory(reports / "prepare")
    shutil.copyfile(destination / "split_list.csv", output / "split_list.csv")
    groups = sorted({r["group"] for r in records})
    write_csv(output / "group_counts.csv", [dict(group=g, **{s: group_counts[g, s] for s in SPLITS}) for g in groups])
    write_csv(output / "class_counts.csv", [dict(split=s, class_name=name, boxes=class_counts[s, i])
                                             for s in SPLITS for i, name in enumerate(CLASS_NAMES)])
    write_json(output / "summary.json", dict(started_at=started, dataset=str(destination), counts=dict(counts),
        dataset_hash=result["dataset_hash"], split_hash=result["split_hash"], **result["resplit"]))
    print(f"Dataset: {destination}\nCounts: {dict(counts)}\nReport: {output}")
    return destination, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=conversion.DEFAULT_WARPED, help="warped_persp0 폴더")
    parser.add_argument("--originals", type=Path, default=conversion.DEFAULT_SRC, help="원본 라벨과 목록이 있는 PCBData 폴더")
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset/DeepPCB-resplit")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/yolo_resplit_experiment")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.source, args.dataset, args.output, args.seed, args.originals)


if __name__ == "__main__":
    main()
