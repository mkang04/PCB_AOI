"""DeepPCB(PCBData)를 YOLO 형식으로 변환하고 train/val/test로 나눈다.

- 공식 test.txt 500장은 그대로 test로 쓴다(논문 결과와 같은 시험지로 비교하기 위해).
- 공식 trainval.txt 1,000장에서 그룹(PCB 기판)별 비율에 맞춰 val 150장을 떼어 낸다(seed 고정).
- 검사 이미지(_test.jpg)만 쓰고 템플릿(_temp.jpg)은 쓰지 않는다.
- 라벨: 'x1 y1 x2 y2 type'(픽셀, type 1~6) → 'class cx cy w h'(0~1 정규화, class 0~5)
- 파일 이름은 공식 평가 파일(gt.zip)과 같은 '번호' 형식으로 맞춘다. 예: 20085000.jpg / 20085000.txt

사용 예:
    python tools/4-0_deeppcb_to_yolo.py                       # 로컬 기본 경로
    python tools/4-0_deeppcb_to_yolo.py --src /content/PCBData --dst /content/DeepPCB-yolo   # Colab

Colab에서는 --src /content/PCBData --dst /content/DeepPCB-yolo를 붙여 실행합니다.
"""
import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "dataset" / "DeepPCB" / "PCBData"
DEFAULT_DST = ROOT / "dataset" / "DeepPCB-yolo"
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC, help="PCBData 폴더")
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST, help="결과 폴더")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="결과 폴더가 있으면 지우고 다시 만든다")
    args = parser.parse_args()

    if args.dst.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.dst} 가 이미 있다. 다시 만들려면 --overwrite")
        shutil.rmtree(args.dst)

    trainval = read_list(args.src / "trainval.txt")
    test = read_list(args.src / "test.txt")
    if {x["id"] for x in trainval} & {x["id"] for x in test}:
        raise SystemExit("trainval과 test에 같은 이미지가 있다")
    val_ids = pick_val(trainval, args.seed)
    test_ids = {x["id"] for x in test}

    rows = []
    for item in trainval + test:
        split = "test" if item["id"] in test_ids else ("val" if item["id"] in val_ids else "train")
        yolo_lines = convert_label(args.src / item["label"])
        img_out = args.dst / split / "images"
        lbl_out = args.dst / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.src / item["img"], img_out / f"{item['id']}.jpg")
        (lbl_out / f"{item['id']}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        rows.append({"file": f"{item['id']}.jpg", "group": item["group"], "split": split, "n_boxes": len(yolo_lines)})

    rows.sort(key=lambda r: r["file"])
    # newline="" 와 lineterminator 고정: 운영체제가 달라도 같은 해시가 나오게 한다
    with open(args.dst / "split_list.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    # Ultralytics용 data.yaml (path 생략 → 이 yaml이 있는 폴더 기준)
    yaml_lines = ["train: train/images", "val: val/images", "test: test/images", f"nc: {len(CLASS_NAMES)}", "names:"]
    yaml_lines += [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    (args.dst / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # 요약 출력
    print(f"seed={args.seed}, 결과: {args.dst}")
    for s in ("train", "val", "test"):
        sel = [r for r in rows if r["split"] == s]
        print(f"  {s:5s}: 이미지 {len(sel):4d}장, 박스 {sum(r['n_boxes'] for r in sel):5d}개")


if __name__ == "__main__":
    main()
