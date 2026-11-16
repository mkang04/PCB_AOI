"""3-3의 저장 결과를 대시보드용 목록으로 읽는다."""

import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_LABELS = {
    "open": "단선", "short": "합선", "mousebite": "마우스바이트",
    "spur": "돌기", "copper": "잔동", "pin-hole": "핀홀",
    "background": "배경", "unclassified": "미분류",
}
RESULT_LABELS = {
    "detected": "후보 있음", "clear": "후보 없음",
    "skipped": "검사 제외", "unavailable": "결과 확인 필요",
}
REGISTRATION_LABELS = {"ok": "정합 양호", "review": "검토 필요", "failed": "정합 실패"}


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"JSON 객체가 필요합니다. {path}")
    return data


def resolve_saved_path(value):
    """다른 PC에서 저장된 경로는 현재 프로젝트의 outputs·dataset 위치로 연결한다."""
    if not value:
        return None
    path = Path(str(value).replace("\\", "/"))
    candidate = path if path.is_absolute() else PROJECT_ROOT / path
    if candidate.exists():
        return candidate
    for anchor in ("outputs", "dataset"):
        if anchor in path.parts:
            return PROJECT_ROOT.joinpath(*path.parts[path.parts.index(anchor):])
    return candidate


def load_results(root):
    root = Path(root)
    summary = read_json(root / "summary.json")
    records = summary.get("records")
    if not isinstance(records, list):
        raise ValueError("summary.json에 검사별 records 목록이 없습니다.")
    rows, candidates, issues = [], [], []
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("검사 기록은 JSON 객체여야 합니다.")
        image_id = str(record.get("id", ""))
        if (not image_id or image_id in (".", "..") or Path(image_id).name != image_id
                or "/" in image_id or "\\" in image_id):
            raise ValueError("검사 ID가 올바르지 않습니다.")
        if image_id in seen:
            raise ValueError(f"중복 검사 ID가 있습니다. {image_id}")
        seen.add(image_id)
        row = dict(id=image_id, status="skipped", candidate_count=None, types="",
                   registration_status=record.get("registration_status", ""),
                   manual_judgment=record.get("manual_judgment") or "미검토",
                   diagnosis_path=record.get("diagnosis_path"),
                   error=record.get("error") or "", result_path=str(root / image_id / "candidates.json"))
        if record.get("status") == "processed":
            try:
                result = read_json(row["result_path"])
                items = result["candidates"]
                if result.get("id") != image_id or result.get("status") != "processed":
                    raise ValueError("검사 ID 또는 처리 상태가 일치하지 않습니다.")
                if not isinstance(items, list) or result.get("candidate_count") != len(items):
                    raise ValueError("후보 목록과 후보 개수가 일치하지 않습니다.")
                sample_candidates = []
                for index, item in enumerate(items):
                    if not isinstance(item, dict):
                        raise ValueError("후보는 JSON 객체여야 합니다.")
                    box = item["bbox"]
                    if (not isinstance(box, list) or len(box) != 4
                            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
                            or box[0] < 0 or box[1] < 0 or box[2] <= box[0] or box[3] <= box[1]):
                        raise ValueError("후보 BBox 좌표가 올바르지 않습니다.")
                    name = item.get("class_name") or "unclassified"
                    if name not in CLASS_LABELS:
                        raise ValueError(f"알 수 없는 결함 종류입니다. {name}")
                    sample_candidates.append(dict(id=image_id, index=index, type=CLASS_LABELS[name],
                        x1=box[0], y1=box[1], x2=box[2], y2=box[3], area_pixels=item.get("area_pixels")))
                candidates.extend(sample_candidates)
                row.update(status="detected" if items else "clear", candidate_count=len(items),
                    types=", ".join(sorted({c["type"] for c in sample_candidates})),
                    diagnosis_path=result.get("diagnosis_path", row["diagnosis_path"]))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                row.update(status="unavailable", error=str(exc))
                issues.append(f"{image_id} · {exc}")
        elif record.get("status") != "skipped":
            row.update(status="unavailable", error="알 수 없는 처리 상태입니다.")
            issues.append(f"{image_id} · {row['error']}")
        rows.append(row)
    if summary.get("total") != len(rows):
        issues.append("summary.json의 total과 검사 목록 개수가 다릅니다.")
    return summary, rows, candidates, issues


def summarize_rows(rows):
    processed = [r for r in rows if r["status"] in ("detected", "clear")]
    detected = sum(r["status"] == "detected" for r in processed)
    return dict(total=len(rows), processed=len(processed), detected=detected,
                clear=len(processed) - detected,
                excluded=sum(r["status"] == "skipped" for r in rows),
                unavailable=sum(r["status"] == "unavailable" for r in rows),
                candidate_total=sum(r["candidate_count"] for r in processed),
                detection_rate=detected / len(processed) if processed else None)
