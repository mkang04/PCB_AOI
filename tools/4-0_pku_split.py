"""PKU-Market-PCB 원본 693장만 골라 train/val/test(70/15/15)로 다시 나눈다.

- 기존 train/valid/test는 같은 원본의 변형본이 서로 섞여 있어(데이터 누수) 쓰지 않는다.
- 원본 = train 폴더에서 '보드_결함_번호.jpg' 형태(변형 번호 _1~_3이 없는 파일).
- 보드 x 결함 종류(60그룹)별로 비율을 맞추는 층화 분할을 한다.
- 결과: dataset/PKU-split/{train,val,test}/{images,labels}, split_list.csv, data.yaml
"""
import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset" / "PKU-Market-PCB"
DST = ROOT / "dataset" / "PKU-split"
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
# 원본 파일 이름: 01_missing_hole_01.jpg (변형본은 끝에 _1, _2, _3이 더 붙는다)
ORIG_PATTERN = re.compile(r"^(\d{2})_([a-z_]+?)_(\d{2})\.jpg$")


def load_class_names():
    # Class.txt 예: 'Missing_hole', 'Mouse_bite', ...
    text = (SRC / "Class.txt").read_text(encoding="utf-8")
    return re.findall(r"'([^']+)'", text)


def collect_originals():
    groups = defaultdict(list)
    for img in sorted((SRC / "train" / "images").glob("*.jpg")):
        m = ORIG_PATTERN.match(img.name)
        if not m:
            continue
        label = SRC / "train" / "labels" / (img.stem + ".txt")
        if not label.exists():
            raise FileNotFoundError(f"라벨 없음: {label}")
        board, defect, _ = m.groups()
        groups[(board, defect)].append(img)
    return groups


def allocate(groups, seed):
    """그룹별로 15%씩 val/test에 배정한다. 소수점 나머지는 전체 목표 수에 맞게 큰 순서대로 나눠 준다."""
    rng = random.Random(seed)
    total = sum(len(v) for v in groups.values())
    keys = sorted(groups)
    counts = {k: {} for k in keys}
    for split in ("val", "test"):
        target = round(total * RATIOS[split])
        exact = {k: len(groups[k]) * RATIOS[split] for k in keys}
        for k in keys:
            counts[k][split] = int(exact[k])
        remain = target - sum(counts[k][split] for k in keys)
        # 나머지가 큰 그룹부터 1장씩 더 준다(동률은 seed로 무작위)
        order = sorted(keys, key=lambda k: (-(exact[k] - int(exact[k])), rng.random()))
        for k in order[:remain]:
            counts[k][split] += 1

    assignment = {}
    for k in keys:
        files = groups[k][:]
        rng.shuffle(files)
        n_val, n_test = counts[k]["val"], counts[k]["test"]
        if n_val + n_test >= len(files):
            raise ValueError(f"그룹 {k}의 train이 비게 된다")
        for i, f in enumerate(files):
            assignment[f] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    return assignment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="기존 PKU-split 폴더를 지우고 다시 만든다")
    args = parser.parse_args()

    if DST.exists():
        if not args.overwrite:
            raise SystemExit(f"{DST} 가 이미 있다. 다시 만들려면 --overwrite")
        shutil.rmtree(DST)

    names = load_class_names()
    groups = collect_originals()
    assignment = allocate(groups, args.seed)

    rows = []
    for img, split in sorted(assignment.items(), key=lambda x: x[0].name):
        label = SRC / "train" / "labels" / (img.stem + ".txt")
        for sub, src in (("images", img), ("labels", label)):
            out = DST / split / sub
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / src.name)
        board, defect, _ = ORIG_PATTERN.match(img.name).groups()
        n_boxes = sum(1 for line in label.read_text().splitlines() if line.strip())
        rows.append({"file": img.name, "board": board, "defect": defect, "split": split, "n_boxes": n_boxes})

    with open(DST / "split_list.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Ultralytics용 data.yaml (path 생략 → 이 yaml이 있는 폴더 기준)
    yaml_lines = ["train: train/images", "val: val/images", "test: test/images", f"nc: {len(names)}", "names:"]
    yaml_lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    (DST / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # 요약 출력
    summary = defaultdict(lambda: [0, 0])
    for r in rows:
        summary[r["split"]][0] += 1
        summary[r["split"]][1] += r["n_boxes"]
    print(f"원본 {len(rows)}장, 그룹 {len(groups)}개, seed={args.seed}")
    for s in ("train", "val", "test"):
        print(f"  {s:5s}: 이미지 {summary[s][0]:3d}장, 박스 {summary[s][1]:4d}개")


if __name__ == "__main__":
    main()
