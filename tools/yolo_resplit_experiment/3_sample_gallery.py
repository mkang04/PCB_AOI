"""시스템 평가 샘플을 서버 없이 열 수 있는 단일 HTML 갤러리로 저장합니다.

python tools/yolo_resplit_experiment/3_sample_gallery.py
"""

import argparse
import base64
from html import escape
import hashlib
import importlib.util
from io import BytesIO
from pathlib import Path
import sys

from PIL import Image, ImageDraw
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detection_experiment import CLASS_NAMES, ROOT, file_hash, read_json, validate_predictions, write_json
from run_paths import create_run_directory, latest_run

spec = importlib.util.spec_from_file_location("system_evaluation", Path(__file__).with_name("2_evaluate_system.py"))
system = importlib.util.module_from_spec(spec)
spec.loader.exec_module(system)


def select_samples(images, scores, records):
    errors = sorted((r for r in images if scores[r["id"]]["fp"] + scores[r["id"]]["fn"]),
                    key=lambda r: (-(scores[r["id"]]["fp"] + scores[r["id"]]["fn"]), r["id"]))[:20]
    fallback = [r for r in images if r["model"] == "warped"]
    short = [r for r in images if any(b["class_id"] == CLASS_NAMES.index("short")
                                     for b in records[r["id"]]["truth"] + r["predictions"])][:10]
    correct = [r for r in images if r["model"] == "aligned" and scores[r["id"]]["tp"]
               and not scores[r["id"]]["fp"] and not scores[r["id"]]["fn"]][:5]
    return list({r["id"]: r for r in errors + fallback + short + correct}.values())


def panel(path, record, predictions, title, data=None):
    data = path.read_bytes() if data is None else data
    if hashlib.sha256(data).hexdigest() != record["image_sha256"]:
        raise ValueError(f"학습 당시 이미지와 해시가 다릅니다: {path}")
    with Image.open(BytesIO(data)) as source:
        if source.size != (record["width"], record["height"]):
            raise ValueError(f"이미지 크기가 다릅니다: {path}")
        image = system.evaluation.draw_boxes(source, record["truth"], predictions)
    draw = ImageDraw.Draw(image)
    for box in predictions:
        x, y = box["bbox"][:2]
        draw.text((x, min(record["height"] - 12, y + 12)), f'{box["score"]:.2f}',
                  fill="red", stroke_width=1, stroke_fill="black")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<figure><figcaption>{escape(title)}</figcaption><a href="data:image/png;base64,{data}" download="{escape(record["id"])}.png"><img alt="{escape(title)}" src="data:image/png;base64,{data}" loading="lazy"></a></figure>'


def aligned_panel(path, record, warped_path, warped_record, predictions):
    title = "② 정합 영상 · aligned 예측"
    if path.is_file() and file_hash(path) == record["image_sha256"]:
        return panel(path, record, predictions, title)
    if file_hash(warped_path) != warped_record["image_sha256"]:
        raise ValueError(f"정합 재생성용 원본 해시가 다릅니다: {warped_path}")
    source = cv2.imdecode(np.frombuffer(warped_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if source is None:
        raise ValueError(f"원본 이미지를 읽지 못했습니다: {warped_path}")
    aligned = cv2.warpPerspective(source, np.asarray(record["alignment"]["H"], dtype=float),
                                  (record["width"], record["height"]), borderValue=255)
    ok, encoded = cv2.imencode(".png", aligned)
    if not ok:
        raise ValueError("정합 이미지 PNG 생성 실패")
    return panel(path, record, predictions, title + " (H로 재생성 · 원본 해시 일치)", encoded.tobytes())


def build_gallery(run, dataset_root, split, output_base):
    summary = read_json(run / "summary.json")
    manifests = {name: system.load_evaluation_manifest(summary["inputs"][name]["manifest"])
                 for name in ("warped", "aligned")}
    for name, manifest in manifests.items():
        if manifest["dataset_hash"] != summary["dataset_hashes"][name]:
            raise ValueError(f"평가 당시 manifest와 다릅니다: {name}")
    records = system.check_pair(manifests["warped"], manifests["aligned"])
    aligned_records = {r["id"]: r for r in manifests["aligned"]["records"]}
    aligned_source = summary["sources"]["aligned"]
    if file_hash(aligned_source["path"]) != aligned_source["sha256"]:
        raise ValueError("평가 후 aligned 예측 파일이 변경됐습니다")
    bundle = read_json(aligned_source["path"])
    validate_predictions(bundle, manifests["aligned"])
    aligned_predictions = {r["id"]: r for r in bundle["images"]}
    images = [r for r in read_json(run / "routed_predictions.json")["images"] if r["split"] == split]
    scores = {r["id"]: r for r in read_json(run / "per_image.json")
              if r["split"] == split and r["method"] == "system" and r["iou"] == .3}
    if not images or {r["id"] for r in images} != scores.keys():
        raise ValueError("최종 예측과 이미지별 평가의 ID가 다릅니다")
    samples = select_samples(images, scores, records)
    cards = []
    for image in samples:
        key = image["id"]
        record, score = records[key], scores[key]
        actual = system.evaluation.evaluate_image(image["predictions"], record["truth"], .3)["classification"]
        if any(actual[k] != score[k] for k in ("tp", "fp", "fn")):
            raise ValueError(f"최종 예측과 저장된 점수가 다릅니다: {key}")
        warped_path = dataset_root / "warped_inverse_H" / record["image"]
        panels = panel(warped_path, record, [], "① 틀어진 원본 · 정답만")
        if image["model"] == "aligned":
            aligned_record = aligned_records[key]
            boxes = [b for b in aligned_predictions[key]["predictions"] if b["score"] >= summary["confidence"]]
            panels += aligned_panel(dataset_root / "aligned_H" / aligned_record["image"], aligned_record,
                                    warped_path, record, boxes)
        else:
            panels += '<figure class="fallback"><p>② 예비 모델 사용</p><p>정합 영상을 사용하지 않고<br>틀어진 원본을 직접 검사했습니다.</p></figure>'
        panels += panel(warped_path, record, image["predictions"], "③ 최종 결과 · 틀어진 좌표")
        short = any(b["class_id"] == CLASS_NAMES.index("short") for b in record["truth"] + image["predictions"])
        tags = f'{image["model"]} ' + ('error ' if score["fp"] or score["fn"] else 'correct ') + ('short' if short else '')
        heading = f'{key} · {image["model"]} · TP {score["tp"]} / FP {score["fp"]} / FN {score["fn"]}'
        cards.append(f'<article data-tags="{tags}" data-id="{escape(key)}"><h2>{escape(heading)}</h2><p>상태: {escape(image["status"])} · 배정 이유: {escape(image["reason"])}</p><div class="panels">{panels}</div></article>')
    html = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>YOLO 시스템 샘플 확인</title><style>body{font:16px sans-serif;margin:24px;background:#f3f5f7;color:#17202a}header,article{background:white;padding:20px;margin-bottom:20px;border-radius:10px}nav{position:sticky;top:0;background:#fff;padding:16px;z-index:1;border-bottom:1px solid #ccc}select,input{font:inherit;padding:8px}article[hidden]{display:none}.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0}figcaption{padding:8px;font-weight:bold}img{width:100%;height:auto}.fallback{background:#eee;text-align:center;padding-top:40px}h2{font-size:19px}.green{color:#087f23}.red{color:#c62828}@media(max-width:900px){.panels{grid-template-columns:1fr}}</style>
<header><h1>YOLO11s 시스템 · 샘플 확인</h1>'''
    html += f'<p>{escape(split)} · 전체 {len(images)}장 중 샘플 {len(samples)}장 · confidence {summary["confidence"]} · IoU 0.3</p>'
    html += '<p><span class="green">초록: 정답</span> / <span class="red">빨강: 예측과 confidence</span>. 이미지를 클릭하면 PNG로 저장할 수 있습니다.</p><p>오류가 많은 20장 + 예비 모델 전체 + short 10장 + 정상 검출 5장을 중복 없이 골랐습니다. 대표 성능의 무작위 표본은 아닙니다. 정합·추론은 다시 실행하지 않았습니다.</p></header>'
    html += '<nav><label>보기 <select id="filter"><option value="">전체 샘플</option value="error">오검출·미검출</option><option value="warped">예비 모델</option><option value="aligned">정방향 모델</option><option value="short">short 포함</option><option value="correct">오류 없음</option></select></label> <label>ID 검색 <input id="search" type="search"></label> <span id="count" aria-live="polite"></span></nav>'
    html += ''.join(cards) + '''<script>const filter=document.querySelector('#filter'),search=document.querySelector('#search');function update(){let n=0;document.querySelectorAll('article').forEach(card=>{card.hidden=!(card.dataset.tags.split(' ').includes(filter.value)||!filter.value)||!card.dataset.id.includes(search.value.trim());if(!card.hidden)n++;});document.querySelector('#count').textContent=n+'장 표시';}filter.addEventListener('change',update);search.addEventListener('input',update);update();</script></html>'''
    output, started = create_run_directory(output_base)
    (output / "gallery.html").write_text(html, encoding="utf-8")
    write_json(output / "summary.json", dict(started_at=started, source_run=str(run.resolve()), split=split,
               sample_ids=[r["id"] for r in samples], confidence=summary["confidence"]))
    return output / "gallery.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-run", type=Path, help="생략하면 최신 완료 시스템 평가 사용")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset/DeepPCB-resplit")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/yolo_resplit_experiment/gallery")
    args = parser.parse_args()
    run = args.system_run or latest_run(ROOT / "outputs/yolo_resplit_experiment/system")
    print(build_gallery(run, args.dataset_root, args.split, args.output))


if __name__ == "__main__":
    main()
