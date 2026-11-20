"""0-1의 split을 유지하고 역 H의 warped 라벨과 H의 정합 이미지용 라벨을 별도 저장합니다."""

import argparse
import copy
from collections import Counter, defaultdict
import csv
import hashlib
import importlib
from pathlib import Path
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
from group_split import SPLITS, RATIOS


def load_alignments(roots):
    """자동 진단과 수동 승인·보정 H를 읽는다. 입력 실행 사이 중복 ID는 허용하지 않는다."""
    alignments = {}
    for root in map(Path, roots):
        reviews = {}
        review_path = root / 'manual_reviews.csv'
        if review_path.exists():
            with review_path.open(encoding='utf-8-sig', newline='') as handle:
                reviews = {(row['status'], row['id']): row['judgment'] for row in csv.DictReader(handle)}
        paths = sorted(root.rglob('diagnosis.json'))
        if not paths:
            raise ValueError(f"정합 진단 파일이 없습니다 {root}")
        for path in paths:
            record = read_json(path)
            image_id = record['id']
            if image_id in alignments:
                raise ValueError(f"여러 정합 결과에 동일 ID가 있습니다. 사용할 실행을 하나만 지정하세요 {image_id}")
            judgment = reviews.get((record['status'], image_id))
            approved = judgment == '정합 양호' if judgment is not None else record['status'] == 'ok'
            manual_path = path.with_name('manual_alignment.json')
            selected_path = manual_path if manual_path.exists() else path
            selected = read_json(selected_path)
            if not approved:
                alignments[image_id] = dict(error='정합 불량 또는 미승인')
                continue
            if selected.get('id') != image_id or selected.get('H_direction') != 'warped_to_reference':
                raise ValueError(f"예측 H의 ID 또는 방향이 다릅니다 {selected_path}")
            if manual_path.exists() and selected.get('method') != 'manual_rigid':
                raise ValueError(f"지원하지 않는 수동 보정 형식입니다 {selected_path}")
            matrix = np.asarray(selected.get('H'), dtype=float)
            if matrix.shape != (3,3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
                alignments[image_id] = dict(error='유효한 예측 H 없음')
                continue
            if record.get('config', {}).get('reference', 'temp') != 'temp':
                raise ValueError(f"_temp 기준 정합이 아닙니다 {image_id}")
            alignments[image_id] = dict(H=matrix, path=selected_path, diagnosis=record,
                                       method='manual' if manual_path.exists() else 'automatic')
    return alignments

conversion = importlib.import_module("4-0_deeppcb_to_yolo")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label_boxes(box, inverse, forward, width, height):
    """외접 박스를 다시 회전하지 않고, 같은 다각형을 두 좌표계로 옮긴다."""
    if transform_box(box, inverse, width, height) is None:
        return None
    x1, y1, x2, y2 = box
    points = np.array([[[x1,y1], [x2,y1], [x2,y2], [x1,y2]]], dtype=np.float64)
    warped = cv2.perspectiveTransform(points, inverse)[0].astype(np.float32)
    boundary = np.array([[0,0], [width,0], [width,height], [0,height]], dtype=np.float32)
    area, visible = cv2.intersectConvexConvex(warped, boundary)
    if area <= 0 or visible is None:
        return None
    aligned = cv2.perspectiveTransform(visible.astype(np.float64), forward)
    boxes = []
    for polygon in (visible, aligned):
        points = polygon.reshape(-1, 2)
        low, high = points.min(axis=0), points.max(axis=0)
        bbox = np.clip([*low, *high], [0,0,0,0], [width,height,width,height]).tolist()
        if not np.isfinite(bbox).all() or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return None
        boxes.append(bbox)
    return boxes


def prepare(source, destination, reports, alignments, originals=conversion.DEFAULT_SRC):
    source, destination, reports = (Path(p).resolve() for p in (source, destination, reports))
    if destination.exists():
        raise FileExistsError(f"기존 데이터를 덮어쓰지 않습니다. 새 출력 경로를 지정하세요 {destination}")
    if destination.is_relative_to(source) or reports.is_relative_to(source) or reports.is_relative_to(destination):
        raise ValueError("입력 데이터·출력 데이터·보고서는 별도 폴더를 지정하세요")
    originals = Path(originals).resolve()
    original_items = conversion.read_list(originals / "trainval.txt") + conversion.read_list(originals / "test.txt")
    if len({item["id"] for item in original_items}) != len(original_items):
        raise ValueError("원본 목록에 중복 ID가 있습니다")
    original_lookup = {item['id']: item for item in original_items}
    with (source / 'split_list.csv').open(encoding='utf-8-sig', newline='') as handle:
        splits = list(csv.DictReader(handle))
    if not splits or len({r['id'] for r in splits}) != len(splits):
        raise ValueError("0-1의 split 목록이 없거나 ID가 중복됩니다")
    if {p.stem for p in (source/'labels').glob('*.json')} != {r['id'] for r in splits}:
        raise ValueError("0-1의 split 목록과 warp 메타데이터가 다릅니다")
    if any(r['id'] not in original_lookup or r['split'] not in SPLITS for r in splits):
        raise ValueError("split 목록의 ID 또는 split 값이 잘못됐습니다")
    assignments = {r['id']: r['split'] for r in splits}
    split_groups = {r['id']: r['group'] for r in splits}
    split_info = read_json(source/'split_summary.json') if (source/'split_summary.json').exists() else {}
    items = [original_lookup[r['id']] for r in splits]
    predicted = load_alignments(alignments)
    invalid = {item['id']: predicted.get(item['id'], {}).get('error', '정합 결과 없음')
               for item in items if 'H' not in predicted.get(item['id'], {})}
    if invalid:
        raise ValueError(f"모든 split 이미지는 승인된 H가 필요합니다 ({len(invalid)}장): {dict(list(invalid.items())[:20])}")
    records, dropped = [], []
    pixel_groups = {}
    for item in sorted(items, key=lambda r: r["id"]):
        meta = read_json(source / "labels" / f"{item['id']}.json")
        if meta["id"] != item["id"] or meta["H_direction"] != "test_to_warped" or meta["src_label"] != item["label"]:
            raise ValueError(f"원본과 warp 메타데이터가 다릅니다 {item['id']}")
        if meta['split'] != assignments[item['id']] or item['group'] != split_groups[item['id']]:
            raise ValueError(f"0-1 메타데이터와 split 목록이 다릅니다 {item['id']}")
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
        prediction = predicted[item['id']]
        if image_path.stat().st_mtime > prediction['path'].stat().st_mtime + 1:
            raise ValueError(f"정합 H보다 이미지가 더 최근에 생성됐습니다. 새 이미지로 정합을 다시 실행하세요 {item['id']}")
        diagnosis = prediction['diagnosis']
        moving_name = str(diagnosis.get('moving_path', '')).replace('\\', '/').rsplit('/', 1)[-1]
        if moving_name != image_path.name:
            raise ValueError(f"정합에 사용한 이미지가 다릅니다 {item['id']}")
        moving_input = Path(diagnosis['moving_path'])
        if moving_input.is_file() and file_hash(moving_input) != file_hash(image_path):
            raise ValueError(f"정합 입력과 현재 warped 이미지의 내용이 다릅니다 {item['id']}")
        if 'src_temp' in meta and 'reference_path' in diagnosis:
            reference_name = str(diagnosis['reference_path']).replace('\\', '/').rsplit('/', 1)[-1]
            if reference_name != Path(meta['src_temp']).name:
                raise ValueError(f"정합 기준 _temp 이미지가 다릅니다 {item['id']}")
        matrix = np.linalg.inv(prediction['H'])
        if abs(matrix[2,2]) < 1e-10:
            raise ValueError(f"예측 H의 역행렬을 정규화할 수 없습니다 {item['id']}")
        matrix /= matrix[2,2]
        conversion.convert_label(label_path)
        source_lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        lines, aligned_lines = [], []
        for index, line in enumerate(source_lines):
            x1, y1, x2, y2, cls = map(int, re.split(r"[,\s]+", line.strip()))
            boxes = label_boxes([x1, y1, x2, y2], matrix, prediction['H'], width, height)
            if boxes is None:
                dropped.append(dict(id=item["id"], index=index, reason="clipped_zero_area"))
                continue
            for target, bbox in zip((lines, aligned_lines), boxes):
                x1, y1, x2, y2 = bbox
                target.append(f"{cls-1} {(x1+x2)/2/width:.10f} {(y1+y2)/2/height:.10f} {(x2-x1)/width:.10f} {(y2-y1)/height:.10f}")
        record = dict(id=item["id"], group=item["group"], split=assignments[item['id']],
                      image=str(image_path.relative_to(source)), width=width, height=height,
                      H=matrix.tolist(), H_direction='reference_to_warped', yolo_lines=lines, aligned_lines=aligned_lines,
                      label_source='estimated_alignment_inverse',
                      alignment=dict(method=prediction['method'], path=str(prediction['path'].resolve()),
                                     sha256=file_hash(prediction['path']), H=prediction['H'].tolist(),
                                     H_direction='warped_to_reference'))
        pixel_hash = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        if pixel_hash in pixel_groups and pixel_groups[pixel_hash] != record["group"]:
            raise ValueError("그룹 사이 동일 이미지가 있습니다. 그룹 정보를 확인하세요")
        pixel_groups[pixel_hash] = record["group"]
        # shortcut: 입력은 원본당 변형 1장, 여러 변형을 추가하면 원본 ID로도 묶어야 한다.
        record["pixel_hash"] = pixel_hash
        records.append(record)
    duplicate_splits = defaultdict(set)
    for record in records:
        duplicate_splits[record['pixel_hash']].add(record['split'])
    if any(len(splits) > 1 for splits in duplicate_splits.values()):
        raise ValueError("split 사이 동일 이미지가 있습니다. 0-1의 입력을 확인하세요")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="resplit_", dir=destination.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        summaries, class_rows = {}, []
        group_counts = Counter((r['group'], r['split']) for r in records)
        counts = Counter(r['split'] for r in records)
        for variant in ('warped_inverse_H', 'aligned_H'):
            folder = stage / variant
            folder.mkdir()
            variant_records = copy.deepcopy(records)
            split_rows, duplicates = [], defaultdict(list)
            class_counts = Counter()
            for record in variant_records:
                split = record['split']
                relative_image = f"{split}/images/{record['id']}.png"
                relative_label = f"{split}/labels/{record['id']}.txt"
                image_target, label_target = folder/relative_image, folder/relative_label
                image_target.parent.mkdir(parents=True, exist_ok=True)
                label_target.parent.mkdir(parents=True, exist_ok=True)
                if variant == 'warped_inverse_H':
                    shutil.copyfile(source/record['image'], image_target)
                    lines = record['yolo_lines']
                else:
                    image = cv2.imdecode(np.fromfile(source/record['image'], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                    if image is None:
                        raise ValueError(f"이미지를 읽지 못했습니다 {record['image']}")
                    image = cv2.warpPerspective(image, np.asarray(record['alignment']['H']),
                                               (record['width'], record['height']), borderValue=255)
                    conversion_image = cv2.imencode('.png', image)
                    if not conversion_image[0]:
                        raise OSError(f"정합 이미지 저장 실패 {image_target}")
                    conversion_image[1].tofile(str(image_target))
                    lines = record['aligned_lines']
                    record.update(H=np.eye(3).tolist(), H_direction='reference_to_aligned',
                                  label_source='estimated_alignment_roundtrip')
                label_target.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
                record.pop('yolo_lines')
                record.pop('aligned_lines')
                record.update(image=relative_image, label=relative_label,
                    image_sha256=file_hash(image_target), label_sha256=file_hash(label_target),
                    truth=read_yolo(label_target, record['width'], record['height']))
                pixel_image = cv2.imdecode(np.fromfile(image_target, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                record.pop('pixel_hash')
                pixel_hash = hashlib.sha256(pixel_image.tobytes()).hexdigest()
                duplicates[pixel_hash].append(dict(id=record['id'], split=split))
                class_counts.update((split, b['class_id']) for b in record['truth'])
                split_rows.append(dict(id=record['id'], group=record['group'], split=split, boxes=len(record['truth'])))
            if any(len({r['split'] for r in duplicate}) > 1 for duplicate in duplicates.values()):
                raise ValueError(f"정합 후 split 사이 동일 이미지가 있습니다 {variant}")
            yaml = "train: train/images\nval: val/images\ntest: test/images\nnc: 6\nnames:\n"
            yaml += ''.join(f"  {i}: {name}\n" for i, name in enumerate(CLASS_NAMES))
            (folder/'data.yaml').write_text(yaml, encoding='utf-8')
            for split in SPLITS:
                (folder/f'{split}_ids.txt').write_text(''.join(r['id']+'\n' for r in variant_records if r['split']==split), encoding='utf-8')
            write_csv(folder/'split_list.csv', split_rows)
            result = dict(schema_version=1, coordinate_space='warped_xyxy' if variant=='warped_inverse_H' else 'aligned_xyxy',
                class_names=CLASS_NAMES, records=variant_records, counts=dict(counts), dropped_boxes=dropped,
                dataset_hash=digest(variant_records), split_hash=digest(sorted(assignments.items())),
                data_yaml_sha256=file_hash(folder/'data.yaml'), source_split_sha256=file_hash(folder/'split_list.csv'),
                duplicate_images=[rs for rs in duplicates.values() if len(rs)>1],
                resplit=dict(seed=split_info.get('seed'), ratios=dict(zip(SPLITS,RATIOS)), source=str(source),
                    source_split_sha256=file_hash(source/'split_list.csv'), originals=str(originals),
                    protocol='preserve 0-1 split; estimated-H labels', variant=variant))
            write_json(folder/'manifest.json', result)
            load_manifest(folder)
            summaries[variant] = dict(dataset=str(destination/variant), counts=dict(counts),
                dataset_hash=result['dataset_hash'], split_hash=result['split_hash'], **result['resplit'])
            class_rows.extend(dict(variant=variant, split=s, class_name=name, boxes=class_counts[s,i])
                              for s in SPLITS for i,name in enumerate(CLASS_NAMES))
        write_csv(stage/'split_list.csv', splits)
        stage.rename(destination)
    output, started = create_run_directory(reports / "prepare")
    shutil.copyfile(destination / "split_list.csv", output / "split_list.csv")
    groups = sorted({r["group"] for r in records})
    write_csv(output / "group_counts.csv", [dict(group=g, **{s: group_counts[g, s] for s in SPLITS}) for g in groups])
    write_csv(output / "class_counts.csv", class_rows)
    write_json(output / "summary.json", dict(started_at=started, datasets=summaries, counts=dict(counts)))
    print(f"Dataset: {destination}\nCounts: {dict(counts)}\nReport: {output}")
    print("라벨은 예측 H에서 파생된 값입니다. 독립적인 수작업 정답과 같은 것으로 해석하지 마세요.")
    return destination, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=conversion.DEFAULT_WARPED, help="warped_persp0 폴더")
    parser.add_argument("--originals", type=Path, default=conversion.DEFAULT_SRC, help="원본 라벨과 목록이 있는 PCBData 폴더")
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset/DeepPCB-resplit")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/yolo_resplit_experiment")
    parser.add_argument("--alignment", type=Path, nargs='+', required=True, help="3-2의 정합 실행 폴더 (여러 split 실행 폴더 지정 가능)")
    args = parser.parse_args()
    prepare(args.source, args.dataset, args.output, args.alignment, args.originals)


if __name__ == "__main__":
    main()
