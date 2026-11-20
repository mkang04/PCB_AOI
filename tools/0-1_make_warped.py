"""DeepPCB test 이미지를 무작위 호모그래피로 틀어서 '틀어진 입력'과 정답(H)을 만든다.

규칙
- H 방향: 원본 test 좌표 -> 틀어진 좌표 ("test_to_warped").
  warped = cv2.warpPerspective(test, H, (W, H)) 에 넣은 H를 그대로 저장한다.
- H는 H[2][2] = 1 로 정규화해서 행 순서(3x3 리스트)로 저장한다.
- 시드는 쌍 ID에서 만든다 (seed = int(id)). 누가 언제 돌려도 같은 결과가 나온다.
- 템플릿은 건드리지 않는다. 한 쌍에 H는 하나다.
- 전체 유효 원본에서 그룹별 train/val/test 70/15/15를 고정하고 이미지별 split을 기록한다.
- spec_version 3: split 메타데이터가 바뀌었으므로 이전 체크섬과 일치하지 않는다.
- 기본 변형은 회전만 적용한다. 이동·크기·원근 변형은 기본 0이며 옵션으로 켤 수 있다.
- 이전 데이터와 같은 크기 변형 범위(±5%)가 필요하면 --max-scale 0.05를 지정한다.
- 데이터셋 기준: 짝이 안 맞는 44000020, 90100034를 지운 1,499쌍
  (trainval 1,000 + test 499). 목록에 있어도 temp/test/라벨 중 하나라도 없으면 건너뛴다.

출력
  <out>/images/{id}_test_warp.png   틀어진 test 이미지 (PNG, 무손실)
  <out>/labels/{id}.json            정답 정보 (H, 변형 파라미터, 설정값, split)
  <out>/split_list.csv, group_counts.csv, split_summary.json, train/val/test/trainval.txt

사용 예
  python tools/0-1_make_warped.py --limit 5
  python tools/0-1_make_warped.py --out dataset/warped_rigid  # 크기·원근 변형 없음
  python tools/0-1_make_warped.py --max-scale 0.05           # 크기 변형 ±5% 사용
  python tools/0-1_make_warped.py --list assign_Mihyun.txt
  python tools/0-1_make_warped.py --verify      # 생성 결과를 기준 체크섬과 비교 (생성은 안 함)

재현성
  tools/0-1_warped_checksums.sha256 에 기준 결과(1,499쌍, 2,998개 파일)의 SHA-256이 있다.
  기존 체크섬은 spec_version 2, 크기 변형 ±5% 기준의 역사적 결과다.
  새 split 메타데이터와 기본 크기 변형 설정이 다르므로 새 출력의 체크섬은 일치하지 않는다.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from group_split import RATIOS, SPLITS, assign_splits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "dataset" / "DeepPCB" / "PCBData"
DEFAULT_OUT = PROJECT_ROOT / "dataset" / "warped"
SPEC_VERSION = 3
CHECKSUM_FILE = Path(__file__).resolve().parent / "0-1_warped_checksums.sha256"

INTERP = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR}


def imread_gray(path):
    # 한글 경로에서도 읽히도록 np.fromfile + imdecode 사용
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def imwrite(path, img):
    # 한글 경로에서도 저장되도록 imencode + tofile 사용
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise IOError(path)
    buf.tofile(str(path))


def read_list(path):
    """trainval.txt 형식의 목록 파일을 읽는다. 한 줄 = 한 쌍."""
    lines = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            lines.append((parts[0], parts[1]))
    return lines


def verify(out_dir, checksum_file=CHECKSUM_FILE):
    """출력 폴더의 파일을 기준 체크섬 목록과 비교한다. 모두 같으면 True."""
    expected = {}
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[name.lstrip("*")] = digest  # sha256sum 바이너리 표시(*) 제거

    actual = {p.relative_to(out_dir).as_posix(): p
              for sub in ("images", "labels") for p in (out_dir / sub).glob("*") if p.is_file()}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    differ = sorted(n for n in set(expected) & set(actual)
                    if hashlib.sha256(actual[n].read_bytes()).hexdigest() != expected[n])

    print(f"기준 {len(expected)}개 / 출력 {len(actual)}개")
    for title, names in (("없음", missing), ("기준에 없는 파일", extra), ("내용 다름", differ)):
        if names:
            print(f"{title} {len(names)}개: {', '.join(names[:10])}{' ...' if len(names) > 10 else ''}")
    ok = not (missing or extra or differ)
    print("일치: 기준 결과와 모두 같습니다." if ok else "불일치: 위 목록을 확인하세요.")
    return ok


def random_homography(rng, w, h, args):
    """회전·크기·이동(중심 기준) 후 네 모서리를 살짝 흔들어 원근을 준다."""
    angle = rng.uniform(-args.max_angle, args.max_angle)
    scale = 1.0 + rng.uniform(-args.max_scale, args.max_scale)
    tx = rng.uniform(-args.max_shift, args.max_shift)
    ty = rng.uniform(-args.max_shift, args.max_shift)

    # 이미지 중심 기준 회전·크기 + 이동 (2x3 -> 3x3)
    cx, cy = w / 2.0, h / 2.0
    sim = np.vstack([cv2.getRotationMatrix2D((cx, cy), angle, scale), [0, 0, 1]])
    sim[0, 2] += tx
    sim[1, 2] += ty

    # 원근: 네 모서리를 각각 최대 persp 픽셀씩 무작위로 이동
    # max_persp = 0(기본값)이면 원근 없이 0으로 저장하고, H는 닮음 변환만 남는다.
    if args.max_persp > 0:
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        jitter = np.round(rng.uniform(-args.max_persp, args.max_persp, size=(4, 2)), 4)
        persp = cv2.getPerspectiveTransform(corners, (corners + jitter).astype(np.float32))
    else:
        jitter = np.zeros((4, 2))
        persp = np.eye(3)

    H = persp @ sim
    H = H / H[2, 2]
    params = {
        "angle_deg": round(float(angle), 4),
        "scale": round(float(scale), 6),
        "tx": round(float(tx), 4),
        "ty": round(float(ty), 4),
        "persp_corner_jitter": jitter.tolist(),
        "order": "similarity(center) then perspective",
    }
    return H, params


def main():
    ap = argparse.ArgumentParser(description="DeepPCB 틀어진 입력 + 정답(H) 생성")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="PCBData 폴더")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="출력 폴더")
    ap.add_argument("--list", type=Path, nargs="*",
                    help="처리할 목록 파일(trainval.txt 형식). 없으면 trainval+test 전체")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N쌍만 처리 (0 = 전부)")
    ap.add_argument("--split-seed", type=int, default=42, help="그룹별 70/15/15 분할 seed")
    # 배율은 기본 1로 고정하며, 기존 팀 데이터 재현 시 --max-scale 0.05를 지정한다.
    ap.add_argument("--max-angle", type=float, default=15.0, help="회전 범위 ±도")
    ap.add_argument("--max-scale", type=float, default=0.0, help="크기 범위 ±비율 (기본 0 = 변형 없음, 0.05 = ±5%%)")
    ap.add_argument("--max-shift", type=float, default=0.0, help="이동 범위 ±픽셀 (기본 0 = 이동 없음)")
    ap.add_argument("--max-persp", type=float, default=0.0, help="모서리 흔들기 ±픽셀 (0 = 원근 없음)")
    ap.add_argument("--interp", choices=INTERP, default="nearest", help="보간 방법")
    ap.add_argument("--border", type=int, default=255, help="빈 영역 채우는 값 (255 = 기판 흰색)")
    ap.add_argument("--author", default="", help="생성한 사람 이름")
    ap.add_argument("--verify", action="store_true",
                    help="생성하지 않고 --out 폴더를 기준 체크섬과 비교만 한다")
    args = ap.parse_args()

    if args.verify:
        raise SystemExit(0 if verify(args.out) else 1)

    # 분담 목록·limit과 무관하게 전체 유효 원본에서 같은 split을 계산한다.
    split_of = {}
    for split in ("trainval", "test"):
        for pair, _ in read_list(args.data / f"{split}.txt"):
            split_of[pair] = split

    population = read_list(args.data / "trainval.txt") + read_list(args.data / "test.txt")
    if len({Path(pair).stem for pair, _ in population}) != len(population):
        raise ValueError("원본 목록의 이미지 ID가 중복됩니다")
    population = [(pair, label) for pair, label in population if all((args.data / p).is_file()
                  for p in (pair.replace('.jpg', '_temp.jpg'), pair.replace('.jpg', '_test.jpg'), label))]
    records, pixel_groups = [], {}
    for pair, label in population:
        image = imread_gray(args.data / pair.replace('.jpg', '_test.jpg'))
        pixel_hash = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        group = pair.split('/')[0]
        if pixel_hash in pixel_groups and pixel_groups[pixel_hash] != group:
            raise ValueError("그룹 사이 동일 원본 이미지가 있습니다. 그룹 정보를 확인하세요")
        pixel_groups[pixel_hash] = group
        records.append(dict(id=Path(pair).stem, group=group, pixel_hash=pixel_hash))
    assignments = assign_splits(records, args.split_seed)

    if args.list:
        items = [it for p in args.list for it in read_list(p)]
    else:
        items = read_list(args.data / "trainval.txt") + read_list(args.data / "test.txt")
    # 현재 데이터셋 기준: temp/test/라벨이 모두 있는 쌍만 처리한다.
    missing = [
        pair for pair, label in items
        if not all((args.data / p).exists() for p in (
            pair.replace(".jpg", "_temp.jpg"), pair.replace(".jpg", "_test.jpg"), label))
    ]
    if missing:
        print(f"건너뜀(파일 없음) {len(missing)}쌍: {', '.join(Path(p).stem for p in missing)}")
        items = [it for it in items if it[0] not in set(missing)]
    if args.limit:
        items = items[: args.limit]
    if not items or len({Path(pair).stem for pair, _ in items}) != len(items):
        raise ValueError("처리할 이미지가 없거나 ID가 중복됩니다")
    population_set = set(population)
    if not set(items) <= population_set:
        raise ValueError("지정한 목록이 원본 전체 목록과 다릅니다")
    if (args.out / 'labels').exists() and any((args.out / 'labels').glob('*.json')):
        raise FileExistsError(f"기존 이미지·H와 섞이지 않도록 새 출력 폴더를 지정하세요 {args.out}")

    img_dir = args.out / "images"
    lab_dir = args.out / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)

    for i, (pair, label) in enumerate(items, 1):
        pid = Path(pair).stem
        src_test = pair.replace(".jpg", "_test.jpg")
        src_temp = pair.replace(".jpg", "_temp.jpg")
        test = imread_gray(args.data / src_test)
        h, w = test.shape

        rng = np.random.default_rng(int(pid))
        H, params = random_homography(rng, w, h, args)
        warped = cv2.warpPerspective(
            test, H, (w, h), flags=INTERP[args.interp],
            borderMode=cv2.BORDER_CONSTANT, borderValue=args.border,
        )

        out_image = f"{pid}_test_warp.png"
        imwrite(img_dir / out_image, warped)

        record = {
            "id": pid,
            "split": assignments[pid],
            "original_split": split_of[pair],
            "group": pair.split('/')[0],
            "split_seed": args.split_seed,
            "src_test": src_test,
            "src_temp": src_temp,
            "src_label": label,
            "out_image": out_image,
            "size": [w, h],
            "H": np.round(H, 10).tolist(),
            "H_direction": "test_to_warped",
            "params": params,
            # 생성에 쓴 변형 범위 (다른 값으로 만든 파일이 섞이면 알아채기 위함)
            "ranges": {
                "max_angle_deg": args.max_angle,
                "max_scale": args.max_scale,
                "max_shift_px": args.max_shift,
                "max_persp_px": args.max_persp,
            },
            "seed": int(pid),
            "interp": args.interp,
            "border_value": args.border,
            "spec_version": SPEC_VERSION,
            "author": args.author,
        }
        (lab_dir / f"{pid}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{i}/{len(items)}] {pid} ({record['split']}) angle={params['angle_deg']:+.2f}")

    rows = [dict(id=Path(pair).stem, group=pair.split('/')[0], split=assignments[Path(pair).stem]) for pair, _ in items]
    with (args.out / 'split_list.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['id', 'group', 'split'])
        writer.writeheader()
        writer.writerows(rows)
    for split in (*SPLITS, 'trainval'):
        selected = [(pair, label) for pair, label in items if assignments[Path(pair).stem] == split
                    or (split == 'trainval' and assignments[Path(pair).stem] in ('train', 'val'))]
        (args.out / f'{split}.txt').write_text(''.join(f'{pair} {label}\n' for pair, label in selected), encoding='utf-8')
    groups = sorted({row['group'] for row in rows})
    group_counts = [dict(group=g, **{s: sum(r['group']==g and r['split']==s for r in rows) for s in SPLITS}) for g in groups]
    with (args.out / 'group_counts.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['group', *SPLITS])
        writer.writeheader()
        writer.writerows(group_counts)
    (args.out / 'split_summary.json').write_text(json.dumps(dict(seed=args.split_seed,
        ratios=dict(zip(SPLITS, RATIOS)), counts=dict(Counter(row['split'] for row in rows)),
        groups=group_counts), ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"완료: {len(items)}쌍 -> {args.out} / {dict(Counter(row['split'] for row in rows))}")


if __name__ == "__main__":
    main()
