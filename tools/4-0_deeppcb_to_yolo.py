"""DeepPCB 학습 데이터(DeepPCB-warped-detection)를 만든다.

두 단계로 나뉜다.
1. split   : 공식 목록으로 train/val/test 나누기 기준 파일(split_list.csv)을 만든다.
2. prepare : split_list.csv와 틀어진 이미지(warped_persp0)로 YOLO 형식 학습 데이터,
             manifest.json, data.yaml, 20장 미리보기를 만든다. 결과가 학습 데이터다.

- 공식 test.txt 목록은 그대로 test로 쓴다(논문 결과와 같은 시험지로 비교하기 위해).
- 공식 trainval.txt 1,000장에서 그룹(PCB 기판)별 비율에 맞춰 val 150장을 떼어 낸다(seed 고정).
- 라벨: 'x1 y1 x2 y2 type'(픽셀, type 1~6) → 'class cx cy w h'(0~1 정규화, class 0~5)
- 파일 이름은 공식 평가 파일(gt.zip)과 같은 '번호' 형식으로 맞춘다. 예: 20085000.jpg
- read_list, convert_label, CLASS_NAMES, draw_boxes는 detection_experiment.py, 6-3_compare_detectors.py가 사용한다.

사용 예:
    python tools/4-0_deeppcb_to_yolo.py split               # dataset/DeepPCB-yolo/split_list.csv 생성
    python tools/4-0_deeppcb_to_yolo.py split --overwrite   # 기존 CSV를 덮어쓴다
    python tools/4-0_deeppcb_to_yolo.py prepare             # dataset/DeepPCB-warped-detection 생성
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import random
import re
import shutil
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "dataset" / "DeepPCB" / "PCBData"
DEFAULT_SPLIT_DIR = ROOT / "dataset" / "DeepPCB-yolo"
DEFAULT_WARPED = ROOT / "dataset" / "warped_persp0"
# DeepPCB README의 type 번호 순서(1~6)를 그대로 0~5로 옮긴다
CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
IMG_SIZE = 640  # DeepPCB 이미지는 모두 640x640
VAL_COUNT = 150


def read_list(path):
    """trainval.txt / test.txt 한 줄: 'group20085/20085/20085000.jpg group20085/20085_not/20085000.txt'"""
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        img_rel, label_rel = line.split()
        # 목록에는 '20085000.jpg'로 적혀 있지만 실제 파일은 '20085000_test.jpg'
        img_rel = img_rel[:-4] + "_test.jpg"
        image_id = Path(label_rel).stem
        group = img_rel.split("/")[0]
        items.append({"id": image_id, "group": group, "img": img_rel, "label": label_rel})
    return items


def convert_label(path):
    """픽셀 좌표 박스를 YOLO 형식 줄 목록으로 바꾼다. 형식이 이상하면 바로 멈춘다."""
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        # README는 쉼표 구분이라고 하지만 실제 파일은 공백 구분이라 둘 다 허용
        x1, y1, x2, y2, t = map(int, re.split(r"[,\s]+", raw.strip()))
        if not (1 <= t <= len(CLASS_NAMES)):
            raise ValueError(f"{path}: 알 수 없는 type {t}")
        if not (0 <= x1 < x2 <= IMG_SIZE and 0 <= y1 < y2 <= IMG_SIZE):
            raise ValueError(f"{path}: 좌표 범위 이상 {raw}")
        cx, cy = (x1 + x2) / 2 / IMG_SIZE, (y1 + y2) / 2 / IMG_SIZE
        w, h = (x2 - x1) / IMG_SIZE, (y2 - y1) / IMG_SIZE
        lines.append(f"{t - 1} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    if not lines:
        raise ValueError(f"{path}: 박스가 없다")
    return lines


def draw_boxes(image, truth, predictions=()):
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    for boxes, color, prefix in ((truth, "lime", "GT"), (predictions, "red", "Pred")):
        for box in boxes:
            draw.rectangle(box["bbox"], outline=color, width=2)
            draw.text(tuple(box["bbox"][:2]), f"{prefix} {CLASS_NAMES[box['class_id']]}", fill=color,
                      stroke_width=1, stroke_fill="black")
    return image


# ---------------------------------------------------------------------------
# 1단계: split_list.csv 만들기
# ---------------------------------------------------------------------------

def pick_val(trainval, seed):
    """그룹마다 15%씩 val로 뽑는다. 소수점 나머지는 합계가 VAL_COUNT가 되도록 큰 순서대로 1장씩 더 준다."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for item in sorted(trainval, key=lambda x: x["id"]):
        groups[item["group"]].append(item)
    keys = sorted(groups)
    ratio = VAL_COUNT / len(trainval)
    exact = {g: len(groups[g]) * ratio for g in keys}
    counts = {g: int(exact[g]) for g in keys}
    order = sorted(keys, key=lambda g: (-(exact[g] - counts[g]), rng.random()))
    for g in order[: VAL_COUNT - sum(counts.values())]:
        counts[g] += 1

    val_ids = set()
    for g in keys:
        members = groups[g][:]
        rng.shuffle(members)
        val_ids.update(m["id"] for m in members[: counts[g]])
    return val_ids


def make_split(src, dst, seed, overwrite):
    csv_path = dst / "split_list.csv"
    if csv_path.exists() and not overwrite:
        raise SystemExit(f"{csv_path} 가 이미 있다. 다시 만들려면 --overwrite")

    trainval = read_list(src / "trainval.txt")
    test = read_list(src / "test.txt")
    if {x["id"] for x in trainval} & {x["id"] for x in test}:
        raise SystemExit("trainval과 test에 같은 이미지가 있다")
    val_ids = pick_val(trainval, seed)
    test_ids = {x["id"] for x in test}

    rows = []
    for item in trainval + test:
        split = "test" if item["id"] in test_ids else ("val" if item["id"] in val_ids else "train")
        # 라벨 형식을 검증하고 박스 수만 기록한다(라벨 파일은 만들지 않는다)
        n_boxes = len(convert_label(src / item["label"]))
        rows.append({"file": f"{item['id']}.jpg", "group": item["group"], "split": split, "n_boxes": n_boxes})

    rows.sort(key=lambda r: r["file"])
    dst.mkdir(parents=True, exist_ok=True)
    # newline="" 와 lineterminator 고정: 운영체제가 달라도 같은 해시가 나오게 한다
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    # 요약 출력
    print(f"seed={seed}, 결과: {csv_path}")
    for s in ("train", "val", "test"):
        sel = [r for r in rows if r["split"] == s]
        print(f"  {s:5s}: 이미지 {len(sel):4d}장, 박스 {sum(r['n_boxes'] for r in sel):5d}개")


# ---------------------------------------------------------------------------
# 2단계: 틀어진 이미지로 학습 데이터(DeepPCB-warped-detection) 만들기
# ---------------------------------------------------------------------------

def prepare(src, warped, split_csv, output):
    # detection_experiment가 이 파일의 CLASS_NAMES를 가져가므로 순환 import를 피하려고 함수 안에서 불러온다
    from detection_experiment import digest, file_hash, load_manifest, read_json, read_yolo, transform_box

    if output.exists():
        raise FileExistsError(f"완료 데이터는 유지합니다. 새 폴더를 지정하세요 {output}")
    originals = read_list(src / "trainval.txt") + read_list(src / "test.txt")
    original_ids = [r["id"] for r in originals]
    if len(set(original_ids)) != len(original_ids):
        raise ValueError("공식 목록에 중복 ID가 있습니다")
    originals = {r["id"]: r for r in originals}
    test_ids = {r["id"] for r in read_list(src / "test.txt")}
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
            # 원본 라벨 검증과 클래스 순서는 convert_label과 같게 한다.
            label_path = src / original["label"]
            convert_label(label_path)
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
        from detection_experiment import write_json
        write_json(preview / "index.json", dict(ids=[r["id"] for r in selected], classes=sorted(covered), seed=42))
        write_json(stage / "manifest.json", manifest)
        load_manifest(stage)
        stage.rename(output)
    print(f"준비 완료 {output} / {dict(counts)} / 제외 박스 {len(dropped)} / 미리보기 20장")


def main():
    from detection_experiment import DATASET

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    split_parser = commands.add_parser("split", help="split_list.csv 생성")
    split_parser.add_argument("--src", type=Path, default=DEFAULT_SRC, help="PCBData 폴더")
    split_parser.add_argument("--dst", type=Path, default=DEFAULT_SPLIT_DIR, help="split_list.csv를 저장할 폴더")
    split_parser.add_argument("--seed", type=int, default=42)
    split_parser.add_argument("--overwrite", action="store_true", help="split_list.csv가 있으면 덮어쓴다")

    prepare_parser = commands.add_parser("prepare", help="DeepPCB-warped-detection 학습 데이터 생성")
    prepare_parser.add_argument("--src", type=Path, default=DEFAULT_SRC, help="PCBData 폴더")
    prepare_parser.add_argument("--warped", type=Path, default=DEFAULT_WARPED)
    prepare_parser.add_argument("--split-csv", type=Path, default=DEFAULT_SPLIT_DIR / "split_list.csv")
    prepare_parser.add_argument("--output", type=Path, default=DATASET)

    args = parser.parse_args()
    if args.command == "split":
        make_split(args.src, args.dst, args.seed, args.overwrite)
    else:
        prepare(args.src, args.warped, args.split_csv, args.output)


if __name__ == "__main__":
    main()
