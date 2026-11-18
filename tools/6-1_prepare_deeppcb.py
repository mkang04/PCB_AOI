"""기존 split으로 틀어진 DeepPCB 이미지와 YOLO 라벨, 20장 미리보기를 만든다.

python tools/6-1_prepare_deeppcb.py
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib
from pathlib import Path
import random
import re
import shutil
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from detection_experiment import (CLASS_NAMES, DATASET, ROOT, digest, file_hash, load_manifest,
                                  read_json, read_yolo, transform_box, write_json)


def draw_boxes(image, truth, predictions=()):
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    for boxes, color, prefix in ((truth, "lime", "GT"), (predictions, "red", "Pred")):
        for box in boxes:
            draw.rectangle(box["bbox"], outline=color, width=2)
            draw.text(tuple(box["bbox"][:2]), f"{prefix} {CLASS_NAMES[box['class_id']]}", fill=color,
                      stroke_width=1, stroke_fill="black")
    return image


def prepare(src, warped, split_csv, output):
    if output.exists():
        raise FileExistsError(f"완료 데이터는 유지합니다. 새 폴더를 지정하세요 {output}")
    converter = importlib.import_module("4-0_deeppcb_to_yolo")
    originals = converter.read_list(src / "trainval.txt") + converter.read_list(src / "test.txt")
    original_ids = [r["id"] for r in originals]
    if len(set(original_ids)) != len(original_ids):
        raise ValueError("공식 목록에 중복 ID가 있습니다")
    originals = {r["id"]: r for r in originals}
    test_ids = {r["id"] for r in converter.read_list(src / "test.txt")}
    with split_csv.open(encoding="utf-8-sig", newline="") as handle:
        splits = sorted(csv.DictReader(handle), key=lambda r: r["file"])
    ids = [Path(r["file"]).stem for r in splits]
    counts = Counter(r["split"] for r in splits)
    if len(ids) != len(set(ids)) or set(ids) != set(originals):
        raise ValueError(f"split CSV가 공식 목록 {len(originals)}장과 다르거나 ID가 중복됩니다")
    # 팀 데이터셋 기준(spec_version 2)은 짝이 안 맞는 쌍을 뺀 1,499쌍(test 499)이므로 test 수는 공식 목록에서 가져온다
    if counts != Counter(train=850, val=150, test=len(test_ids)):
        raise ValueError(f"train 850 / val 150 / test {len(test_ids)} split이 필요합니다 {dict(counts)}")
    if {Path(r["file"]).stem for r in splits if r["split"] == "test"} != test_ids:
        raise ValueError("공식 test와 CSV test가 다릅니다")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="prepare_", dir=output.parent) as temporary:
        stage = Path(temporary) / "dataset"
        for split in counts:
            for kind in ("images", "labels"):
                (stage / split / kind).mkdir(parents=True)
        records, dropped = [], []
        hashes = defaultdict(list)
        for row, image_id in zip(splits, ids):
            original = originals[image_id]
            meta = read_json(warped / "labels" / f"{image_id}.json")
            if meta["id"] != image_id or meta["H_direction"] != "test_to_warped" or meta["src_label"] != original["label"]:
                raise ValueError(f"원본과 warp 메타데이터가 다릅니다 {image_id}")
            if row["group"] != original["group"]:
                raise ValueError(f"그룹 정보가 다릅니다 {image_id}")
            image_path = warped / "images" / meta["out_image"]
            image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"이미지를 읽지 못했습니다 {image_path}")
            height, width = image.shape
            if meta["size"] != [width, height] or (width, height) != (640, 640):
                raise ValueError(f"이미지 크기가 다릅니다 {image_id}")
            lines = []
            # 기존 변환기의 원본 라벨 검증과 클래스 순서를 그대로 사용한다.
            label_path = src / original["label"]
            converter.convert_label(label_path)
            raw_labels = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            for index, label in enumerate(raw_labels):
                x1, y1, x2, y2, cls = map(int, re.split(r"[,\s]+", label.strip()))
                source_box = [x1, y1, x2, y2]
                bbox = transform_box(source_box, meta["H"], width, height)
                if bbox is None:
                    dropped.append(dict(id=image_id, index=index, reason="clipped_zero_area"))
                    continue
                x1, y1, x2, y2 = bbox
                lines.append(f"{cls-1} {(x1+x2)/2/width:.10f} {(y1+y2)/2/height:.10f} {(x2-x1)/width:.10f} {(y2-y1)/height:.10f}")
            relative_image = f"{row['split']}/images/{image_id}.png"
            relative_label = f"{row['split']}/labels/{image_id}.txt"
            shutil.copyfile(image_path, stage / relative_image)
            (stage / relative_label).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            image_hash = file_hash(stage / relative_image)
            hashes[hashlib.sha256(image.tobytes()).hexdigest()].append(dict(id=image_id, split=row["split"]))
            records.append(dict(id=image_id, group=original["group"], split=row["split"], width=width, height=height,
                image=relative_image, label=relative_label, image_sha256=image_hash,
                label_sha256=file_hash(stage / relative_label), H=meta["H"],
                truth=read_yolo(stage / relative_label, width, height)))
        duplicates = [items for items in hashes.values() if len(items) > 1]
        if any(len({r["split"] for r in items}) > 1 for items in duplicates):
            raise ValueError(f"split 사이 동일 이미지가 발견됐습니다 {duplicates}")
        manifest = dict(schema_version=1, coordinate_space="warped_xyxy", class_names=CLASS_NAMES,
            counts=dict(counts), split_hash=digest(sorted((r["id"], r["split"]) for r in records)),
            dataset_hash=digest(records), source_split_sha256=file_hash(split_csv),
            dropped_boxes=dropped, duplicate_images=duplicates, records=records)
        for split in counts:
            (stage / f"{split}_ids.txt").write_text("\n".join(r["id"] for r in records if r["split"] == split) + "\n", encoding="utf-8")
        shutil.copyfile(split_csv, stage / "split_list.csv")
        names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
        (stage / "data.yaml").write_text(f"train: train/images\nval: val/images\ntest: test/images\nnc: 6\nnames:\n{names}\n", encoding="utf-8")
        manifest["data_yaml_sha256"] = file_hash(stage / "data.yaml")
        preview = stage / "previews"
        preview.mkdir()
        pool = [r for r in records if r["split"] != "test"]
        random.Random(42).shuffle(pool)
        selected, covered = [], set()
        for record in pool:
            classes = {b["class_id"] for b in record["truth"]}
            if classes - covered:
                selected.append(record)
                covered.update(classes)
        if covered != set(range(6)):
            raise ValueError("train/val 미리보기에 6개 결함 종류가 모두 필요합니다")
        selected += [r for r in pool if r not in selected][:20-len(selected)]
        for record in selected:
            truth = read_yolo(stage / record["label"], record["width"], record["height"])
            with Image.open(stage / record["image"]) as image:
                draw_boxes(image, truth).save(preview / f"{record['id']}.png")
        write_json(preview / "index.json", dict(ids=[r["id"] for r in selected], classes=sorted(covered), seed=42))
        write_json(stage / "manifest.json", manifest)
        load_manifest(stage)
        stage.rename(output)
    print(f"준비 완료 {output} / {dict(counts)} / 제외 박스 {len(dropped)} / 미리보기 20장")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT / "dataset/DeepPCB/PCBData")
    parser.add_argument("--warped", type=Path, default=ROOT / "dataset/warped_persp0")
    parser.add_argument("--split-csv", type=Path, default=ROOT / "dataset/DeepPCB-yolo/split_list.csv")
    parser.add_argument("--output", type=Path, default=DATASET)
    args = parser.parse_args()
    prepare(args.src, args.warped, args.split_csv, args.output)


if __name__ == "__main__":
    main()
