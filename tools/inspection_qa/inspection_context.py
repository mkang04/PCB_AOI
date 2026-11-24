"""저장된 시스템 평가를 질문 응답에 필요한 숫자로 정리한다. 이미지·모델은 읽지 않는다."""

from collections import Counter
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def aggregate(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    return dict(tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)


def load_context(run, split="test", iou=.3, selected_ids=None):
    """selected_ids=None은 전체, []는 조회 0건. 전체 지표는 필터로 바꾸지 않는다."""
    if split not in ("val", "test") or float(iou) not in (.3, .5):
        raise ValueError("split은 val/test, IoU는 0.3/0.5를 지정하세요")
    run = Path(run)
    summary = read_json(run / "summary.json")
    routed = [r for r in read_json(run / "routed_predictions.json")["images"] if r["split"] == split]
    rows = [r for r in read_json(run / "per_image.json")
            if r["split"] == split and r["method"] == "system" and float(r["iou"]) == float(iou)]
    image_ids, row_ids = [r["id"] for r in routed], [r["id"] for r in rows]
    if len(set(image_ids)) != len(image_ids) or len(set(row_ids)) != len(row_ids) or set(image_ids) != set(row_ids):
        raise ValueError("이미지 결과와 평가 ID에 중복 또는 불일치가 있습니다")
    if len(routed) != summary["results"][split]["images"]:
        raise ValueError("이미지 수가 평가 summary와 다릅니다")
    selected = set(image_ids) if selected_ids is None else set(selected_ids)
    if not selected <= set(image_ids):
        raise ValueError("현재 split에 없는 이미지 ID가 선택됐습니다")
    scores = {r["id"]: r for r in rows}
    images = []
    for result in routed:
        score = scores[result["id"]]
        images.append(dict(id=result["id"], model=result["model"], status=result["status"],
            reason=result["reason"], tp=score["tp"], fp=score["fp"], fn=score["fn"],
            prediction_count=len(result["predictions"]),
            predicted_classes=dict(Counter(str(p["class_id"]) for p in result["predictions"]))))
    view = [r for r in images if r["id"] in selected]
    metrics = summary["results"][split]["scores"]["system"][str(float(iou))]
    return dict(run=run.name, split=split, iou=float(iou), confidence=summary["confidence"],
        total_images=len(images), metrics=metrics["classification"], per_class=metrics["per_class"],
        routes=dict(Counter(r["model"] for r in images)), images=images,
        view=dict(image_count=len(view), prediction_count=sum(r["prediction_count"] for r in view),
                  metrics=aggregate(view), ids=[r["id"] for r in view]))
