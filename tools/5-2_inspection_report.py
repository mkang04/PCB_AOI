"""저장된 검사 결과와 정답 비교 수치로 독립 HTML 보고서를 만든다."""

from collections import Counter
from datetime import datetime, timedelta, timezone
from html import escape
import json
from pathlib import Path
from uuid import uuid4

import importlib
import sys

# 5-3 파일 이름이 숫자로 시작해 일반 import로는 불러올 수 없으므로, 파일 이름으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parent))
_results = importlib.import_module("5-3_inspection_results")
CLASS_LABELS, RESULT_LABELS, summarize_rows = _results.CLASS_LABELS, _results.RESULT_LABELS, _results.summarize_rows


KST = timezone(timedelta(hours=9))


def aggregate_metrics(records):
    counts = {key: sum(record[key] for record in records) for key in ("tp", "fp", "fn")}
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return dict(**counts, precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)


def percent(value):
    return f"{value:.2%}" if value is not None else "계산 불가"


def table(headers, rows):
    heading = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>"


def build_report(title, source_name, summary, rows, candidates, filters, source_modified,
                 evaluation=None, evaluation_error=None, issues=(), generated_at=None):
    if not rows:
        raise ValueError("보고서에 포함할 검사 결과가 없습니다.")
    generated_at = generated_at or datetime.now(KST)
    stats = summarize_rows(rows)
    ids = {row["id"] for row in rows}
    selected_candidates = [c for c in candidates if c["id"] in ids]
    if len(selected_candidates) != stats["candidate_total"]:
        raise ValueError("보고서의 후보 개수와 검사별 집계가 다릅니다. 결과를 새로고침하세요.")
    counts = Counter(c["type"] for c in selected_candidates)
    options = summary.get("options", {})
    sections = [
        f"<h1>{escape(title)}</h1>",
        table(["항목", "값"], [
            ("보고서 생성 시각", generated_at.astimezone(KST).strftime("%Y-%m-%d %H:%M:%S KST")),
            ("결과 폴더", source_name), ("데이터 분할", options.get("split", "all")),
            ("원본 summary 수정 시각", source_modified.astimezone(KST).strftime("%Y-%m-%d %H:%M:%S KST")),
            *[(key, value or "전체") for key, value in filters.items()],
        ]),
        "<h2>검사 결과 요약</h2>",
        table(["지표", "값"], [
            ("보고서 대상 이미지", f"{stats['total']:,}장"),
            ("검사 완료", f"{stats['processed']:,}장"),
            ("후보 있음", f"{stats['detected']:,}장"), ("후보 없음", f"{stats['clear']:,}장"),
            ("검사 제외", f"{stats['excluded']:,}장"),
            ("결과 확인 필요", f"{stats['unavailable']:,}장"),
            ("후보 합계", f"{stats['candidate_total']:,}개"),
            ("후보 검출 이미지 비율", percent(stats["detection_rate"])),
        ]),
        "<p>후보 검출 이미지 비율은 후보가 있는 이미지 수를 유효하게 읽은 검사 완료 이미지 수로 나누어 계산한다. "
        "종류 필터를 적용하면 선택된 이미지의 모든 후보를 포함한다. 후보의 최종 불량 여부는 검토가 필요하다.</p>",
        "<h2>예측 종류별 후보 분포</h2>",
    ]
    if counts:
        type_rows = [(name, count, len({c["id"] for c in selected_candidates if c["type"] == name}),
                      percent(count / stats["candidate_total"])) for name, count in counts.most_common()]
        sections.append(table(["예측 종류", "후보 수", "포함 이미지 수", "전체 후보 중 비중"], type_rows))
        maximum = max(counts.values())
        leaders = ", ".join(name for name, count in counts.items() if count == maximum)
        sections.append(f"<p>가장 많이 집계된 후보 종류는 {escape(leaders)}이며, 종류당 {maximum:,}개이다.</p>")
    else:
        sections.append("<p>조회 범위에서 집계된 결함 후보가 없다.</p>")
    sections.append("<h2>정답 비교 평가</h2>")
    processed_ids = {r["id"] for r in rows if r["status"] in ("detected", "clear")}
    evaluation_rows = []
    if evaluation is not None:
        try:
            images = evaluation["images"]
            if not isinstance(images, list):
                raise ValueError("평가 이미지 목록이 올바르지 않습니다.")
            evaluation_rows = [r for r in images if r["id"] in processed_ids]
            if len({r["id"] for r in evaluation_rows}) != len(evaluation_rows):
                raise ValueError("평가 이미지 ID가 중복되었습니다.")
            for record in evaluation_rows:
                if any(type(record[key]) is not int or record[key] < 0 for key in ("tp", "fp", "fn")):
                    raise ValueError("평가 TP·FP·FN 값이 올바르지 않습니다.")
                if record.get("candidate_count") != sum(c["id"] == record["id"] for c in selected_candidates):
                    raise ValueError("평가 파일과 현재 후보 수가 다릅니다. 평가를 다시 실행하세요.")
        except (KeyError, ValueError, TypeError) as exc:
            evaluation_rows = []
            evaluation_error = str(exc)
    if evaluation_rows:
        metrics = aggregate_metrics(evaluation_rows)
        sections.append(f"<p>보고서 대상 중 평가 포함 {len(evaluation_rows):,}장, "
                        f"평가 미포함 {stats['total'] - len(evaluation_rows):,}장이다. "
                        "포함된 이미지의 TP·FP·FN 합계로 micro 지표를 계산했다.</p>")
        sections.append(table(["TP", "FP", "FN", "Precision", "Recall", "F1"], [[
            metrics["tp"], metrics["fp"], metrics["fn"], percent(metrics["precision"]),
            percent(metrics["recall"]), percent(metrics["f1"]),
        ]]))
        sections.append(f"<p>위치 매칭 IoU 기준은 {escape(str(evaluation.get('iou_threshold', '미기록')))}이다. "
                        f"오탐 후보는 {metrics['fp']:,}개, 미탐 정답은 {metrics['fn']:,}개로 집계되었다.</p>")
        typed = [r["classification"] for r in evaluation_rows if isinstance(r.get("classification"), dict)]
        if typed:
            try:
                class_rows = []
                for class_id in range(1, 7):
                    records = [c for image in typed for c in image["per_class"] if c["class_id"] == class_id]
                    if len(records) != len(typed):
                        raise ValueError("종류별 평가 목록이 올바르지 않습니다.")
                    if any(type(c[key]) is not int or c[key] < 0 for c in records for key in ("tp", "fp", "fn")):
                        raise ValueError("종류별 평가 수치가 올바르지 않습니다.")
                    value = aggregate_metrics(records)
                    name = CLASS_LABELS.get(records[0]["class_name"], records[0]["class_name"])
                    class_rows.append([name, value["tp"], value["fp"], value["fn"],
                                       percent(value["precision"]), percent(value["recall"]), percent(value["f1"])])
                sections.append(f"<h3>위치와 종류 일치 평가</h3><p>종류 평가 포함 이미지는 {len(typed):,}장이다.</p>")
                sections.append(table(["종류", "TP", "FP", "FN", "Precision", "Recall", "F1"], class_rows))
            except (KeyError, TypeError, ValueError) as exc:
                sections.append(f"<p>종류별 평가 확인이 필요하다. {escape(str(exc))}</p>")
    else:
        sections.append("<p>보고서 범위에서 사용할 수 있는 정답 비교 평가가 없다.</p>")
    if evaluation_error:
        sections.append(f"<p>평가 파일 확인 사항 · {escape(evaluation_error)}</p>")
    reasons = Counter(r["error"] or "사유 미기록" for r in rows if r["status"] in ("skipped", "unavailable"))
    sections.append("<h2>검사 제외 및 데이터 확인 사항</h2>")
    sections.append(table(["사유", "이미지 수"], reasons.most_common()) if reasons else "<p>집계된 검사 제외·결과 확인 필요 항목이 없다.</p>")
    if issues:
        sections.append("<p>선택한 원본 결과 폴더를 읽으며 확인한 사항</p><ul>" +
                        "".join(f"<li>{escape(str(issue))}</li>" for issue in issues) + "</ul>")
    top_rows = sorted((r for r in rows if r["status"] == "detected"),
                      key=lambda r: (-r["candidate_count"], r["id"]))[:10]
    if top_rows:
        sections.append("<h2>후보 수 상위 이미지</h2>" + table(["검사 ID", "후보 수", "예측 종류"],
            [(r["id"], r["candidate_count"], r["types"]) for r in top_rows]))
    sections.extend([
        "<h2>해석 범위</h2><p>수치는 저장된 검출·평가 결과를 집계한 값이다. 제조 공정의 불량 원인을 확정하려면 "
        "공정 정보와 현장 검증이 필요하다. 미분류 후보는 종류 예측 정보가 없는 기존 결과를 포함한다.</p>",
        "<p>검사 시각·생산 LOT 정보가 없어 날짜별 품질 변화는 계산하지 않았다. 상단 시각은 보고서 생성 시각과 "
        "원본 파일 수정 시각이다. 원본 결과를 덮어써도 이 보고서에는 생성 시점의 집계가 보존된다.</p>",
        "<h2>추출 설정</h2><pre>" + escape(json.dumps(options, ensure_ascii=False, indent=2)) + "</pre>",
        "<details><summary>보고서에 포함된 검사 목록</summary>" +
        table(["검사 ID", "상태", "후보 수"], [(r["id"], RESULT_LABELS[r["status"]],
            r["candidate_count"] if r["candidate_count"] is not None else "확인 불가") for r in rows]) + "</details>",
    ])
    return """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>""" + escape(title) + """</title>
<style>
body {font-family: 'Malgun Gothic', sans-serif; color: #2B2B2B; background: #F9F9F9;
      max-width: 1000px; margin: 32px auto; padding: 32px; line-height: 1.7;}
h1 {border-bottom: 5px solid #805B87; padding-bottom: 16px; font-size: 26px;}
h2 {color: #805B87; margin-top: 32px; font-size: 20px;}
h3 {font-size: 17px;} table {border-collapse: collapse; width: 100%; background: white; margin: 12px 0;}
th, td {padding: 9px 12px; border: 1px solid #E3E3E3; text-align: left; overflow-wrap: anywhere;}
th {background: #F6E6EC;} pre {white-space: pre-wrap; overflow-wrap: anywhere; background: white; padding: 16px;}
details {margin-top: 24px;} summary {cursor: pointer; font-weight: bold;}
@media print {body {background: white; margin: 0; padding: 0; font-size: 10pt;}
  h2, h3 {break-after: avoid;} tr {break-inside: avoid;} thead {display: table-header-group;}}
</style></head><body>""" + "\n".join(sections) + "</body></html>"


def save_report(content, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"pcb_report_{datetime.now(KST):%Y%m%d_%H%M%S}_{uuid4().hex}.html"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(content)
    return path
