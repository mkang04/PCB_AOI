"""실행 명령은 python -m streamlit run streamlit_app.py 이다."""

from collections import Counter
from datetime import datetime, timedelta, timezone
from html import escape
import importlib
from pathlib import Path
import json

import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

results = importlib.import_module("tools.5-3_inspection_results")
PROJECT_ROOT, RESULT_LABELS, REGISTRATION_LABELS = results.PROJECT_ROOT, results.RESULT_LABELS, results.REGISTRATION_LABELS
load_results, read_json = results.load_results, results.read_json
resolve_saved_path, summarize_rows = results.resolve_saved_path, results.summarize_rows
reports = importlib.import_module("tools.5-2_inspection_report")
build_report, save_report = reports.build_report, reports.save_report


OUTPUT_ROOT = PROJECT_ROOT / "outputs/akaze_inspection"
CSS = """
<style>
html, body, [data-testid="stApp"], [data-testid="stSidebar"] {
    font-family: 'Malgun Gothic', sans-serif; color: #2B2B2B; background: #F9F9F9;
}
[data-testid="stSidebar"] {
    background: linear-gradient(90deg, rgba(232, 140, 161, .34), rgba(128, 91, 135, .26));
    border-right: 1px solid #D4C3D8;
}
[data-testid="stSidebar"] h3 {color: #805B87;}
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="base-input"] {
    background: #FFFFFF; border-color: #D4C3D8;
}
[data-testid="stSidebar"] button[kind="secondary"] {
    background: #FFFFFF; border-color: #D4C3D8; color: #805B87;
}
[data-testid="stSidebar"] button[kind="secondary"]:hover {background: #F6E6EC; border-color: #805B87;}
[data-testid="stMainBlockContainer"] {max-width: 1680px; padding-top: 2rem;}
h1, h2, h3, p, label, button {font-family: 'Malgun Gothic', sans-serif !important;}
.app-header {background: linear-gradient(90deg, #E88CA1, #805B87);
    padding: 20px 24px; border-radius: 8px; margin-bottom: 24px;}
.app-header h1 {color: #FFFFFF; font-size: 24px; margin: 0; padding: 0; font-weight: 700;}
[data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF; border: 1px solid #E3E3E3; border-radius: 8px;
}
[data-testid="stMetric"] {padding: 16px;}
[data-testid="stMetricLabel"] {color: #6B6B6B;}
[data-testid="stMetricValue"] {color: #805B87; font-size: 30px;}
[data-testid="stImage"] {background: #F2F2F2; border-radius: 8px;}
[data-testid="stTabs"] [aria-selected="true"] {color: #805B87;}
.status {display: inline-block; padding: 6px 12px; border-radius: 6px;
    font-size: 14px; font-weight: 700; margin-bottom: 12px;}
.status-ok {color: #2F7D4F; background: #E6F3EA; border: 1px solid #A9D3B6;}
.status-review {color: #9A5B13; background: #FFF1DD; border: 1px solid #E3C08F;}
.status-failed {color: #A8322D; background: #FBE9E7; border: 1px solid #E0ABA6;}
.status-info {color: #805B87; background: #F3ECF5; border: 1px solid #D4C3D8;}
</style>
"""


@st.cache_data(ttl=30, show_spinner=False)
def cached_results(root, modified):
    return load_results(root)


def show_image(title, path):
    st.markdown(f"**{title}**")
    try:
        if path is None:
            raise FileNotFoundError("이미지 경로 없음")
        with Image.open(path) as source:
            image = ImageOps.contain(source.convert("RGB"), (960, 540))
            canvas = Image.new("RGB", (960, 540), "#F2F2F2")
            canvas.paste(image, ((960 - image.width) // 2, (540 - image.height) // 2))
        st.image(canvas, width="stretch")
    except (OSError, ValueError, UnidentifiedImageError):
        st.info("이미지 없음")


def show_details(row, candidate_rows, root, options):
    try:
        diagnosis_path = resolve_saved_path(row["diagnosis_path"])
        diagnosis = read_json(diagnosis_path) if diagnosis_path else {}
    except (OSError, ValueError, TypeError) as exc:
        st.warning(f"정합 진단을 불러올 수 없습니다. {exc}")
        diagnosis = {}
        diagnosis_path = None
    sample = root / row["id"]
    aligned = diagnosis_path.parent / "aligned.png" if diagnosis_path else None
    if diagnosis.get("white_forced_ok") and diagnosis.get("alignment_status") != "ok":
        try:
            result = read_json(sample / "candidates.json")
            aligned = resolve_saved_path(result.get("inspection_image_path"))
        except (OSError, ValueError):
            aligned = None
    images, panel = st.columns([.78, .22], gap="medium")
    with images:
        left, right = st.columns(2)
        with left:
            show_image("기준 (temp)", resolve_saved_path(diagnosis.get("reference_path")))
        with right:
            show_image("정합 (aligned)", aligned)
        left, right = st.columns(2)
        with left:
            show_image("차영상 (diff)", sample / "diff.png" if row["status"] in ("detected", "clear") else None)
        with right:
            show_image("결과 (BBox)", sample / "overlay.png" if row["status"] in ("detected", "clear") else None)
        if diagnosis.get("white_forced_ok") and diagnosis.get("alignment_status") != "ok":
            st.caption("흰 바탕 강제 OK 처리로 정합 칸에는 실제 검사에 사용한 원본 test를 표시합니다.")
    with panel:
        status = diagnosis.get("status", row["registration_status"])
        label = REGISTRATION_LABELS.get(status, "정합 상태 없음")
        if diagnosis.get("white_forced_ok"):
            label = "정합 양호 (흰 바탕)"
        color = status if status in ("ok", "review", "failed") else "info"
        st.markdown(f'<span class="status status-{color}">{escape(label)}</span>', unsafe_allow_html=True)
        st.write(f"**{row['id']}**")
        st.write(RESULT_LABELS[row["status"]])
        st.metric("결함 후보", row["candidate_count"] if row["candidate_count"] is not None else "—")
        st.caption(f"저장된 수동 판정 · {row['manual_judgment']}")
        if row["error"]:
            st.warning(row["error"])
        with st.expander("검사 설정"):
            st.json(options)
    selected = [c for c in candidate_rows if c["id"] == row["id"]]
    st.markdown("**후보별 종류와 좌표**")
    if selected:
        table = pd.DataFrame(selected).drop(columns="id").rename(columns={
            "index": "후보 번호", "type": "예측 종류", "area_pixels": "검출 면적(px)",
        })
        st.dataframe(table, hide_index=True, width="stretch")
    else:
        st.caption("저장된 결함 후보가 없습니다." if row["status"] == "clear" else "표시할 후보가 없습니다.")


def show_report(root, summary, rows, filtered, candidates, filters, issues):
    title = st.text_input("보고서 제목", value="PCB 검사 분석 보고서", key="report_title")
    scope = st.radio("보고서 범위", ["현재 조회 조건", "결과 폴더 전체"], horizontal=True)
    selected_rows = filtered if scope == "현재 조회 조건" else rows
    report_filters = {"보고서 범위": scope}
    if scope == "현재 조회 조건":
        report_filters.update(filters)
    modified = (root / "summary.json").stat().st_mtime
    context = (str(root), title, tuple(report_filters.items()), modified,
               tuple((r["id"], r["status"], r["candidate_count"]) for r in selected_rows))
    st.caption(f"대상 {len(selected_rows):,}장 · HTML 보고서 · 생성 후 미리보기와 저장이 가능합니다.")
    if st.button("보고서 생성", key="generate_report", disabled=not selected_rows or not title.strip()):
        try:
            evaluation, error = None, None
            try:
                evaluation = read_json(root / "evaluation.json")
            except (OSError, ValueError) as exc:
                error = str(exc)
            now = datetime.now(timezone(timedelta(hours=9)))
            content = build_report(title.strip(), root.name, summary, selected_rows, candidates,
                report_filters, datetime.fromtimestamp(modified, now.tzinfo), evaluation=evaluation,
                evaluation_error=error, issues=issues, generated_at=now)
            st.session_state["analysis_report"] = dict(context=context, html=content,
                filename=f"pcb_report_{now:%Y%m%d_%H%M%S}.html", saved_path=None)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            st.error(f"보고서를 생성할 수 없습니다. {exc}")
            st.session_state.pop("analysis_report", None)
    result = st.session_state.get("analysis_report")
    if result is None or result["context"] != context:
        st.info("제목과 범위를 선택한 뒤 보고서 생성을 누르세요.")
        return
    download, save = st.columns(2)
    with download:
        st.download_button("보고서 HTML 다운로드", result["html"].encode("utf-8"),
                           file_name=result["filename"], mime="text/html", width="stretch")
    with save:
        if st.button("프로젝트에 보고서 저장", key="save_report", width="stretch"):
            try:
                path = save_report(result["html"], OUTPUT_ROOT / "reports")
                result["saved_path"] = str(path.relative_to(PROJECT_ROOT))
            except OSError as exc:
                st.error(f"보고서를 저장할 수 없습니다. {exc}")
    if result["saved_path"]:
        st.success(f"보고서 저장 완료 · {result['saved_path']}")
    st.caption("다운로드한 HTML을 브라우저에서 열고 인쇄 → PDF로 저장하면 PDF 보고서로 보관할 수 있습니다.")
    st.iframe(result["html"], height=650)


def show_comparison():
    folders = sorted((PROJECT_ROOT / "outputs/detector_comparison").glob("*/comparison.json"))
    if not folders:
        st.info("저장된 모델 비교 결과가 없습니다. 공통 평가를 먼저 실행하세요.")
        st.code("python tools/6-3_compare_detectors.py compare")
        return
    path = st.sidebar.selectbox("비교 결과", folders, index=len(folders)-1, format_func=lambda p: p.parent.name)
    try:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        table = pd.read_csv(path.parent / "summary.csv")
        st.subheader("검출 방법 비교")
        st.caption("주 지표는 test 전체 class-aware micro F1, IoU 0.3입니다. 실패 이미지도 FN에 포함됩니다.")
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(f"공통 처리 성공 {len(report['common_success_ids'])}장 · confidence는 val에서만 선택 · 파일 입출력 시간 제외")
        recalls = [dict(method=method, **row) for method, result in report["methods"].items()
                   for row in result["test_all"]["0.3"]["per_class"]]
        st.subheader("결함 종류별 Recall")
        st.dataframe(pd.DataFrame(recalls), hide_index=True, width="stretch")
        st.download_button("비교 HTML 보고서 다운로드", (path.parent / "report.html").read_bytes(),
                           file_name=f"{path.parent.name}.html", mime="text/html")
        st.download_button("비교 CSV 다운로드", (path.parent / "summary.csv").read_bytes(),
                           file_name=f"{path.parent.name}.csv", mime="text/csv")
        st.caption("HTML 보고서에는 오류 예시 이미지가 포함됩니다.")
        with st.expander("실험 환경과 설정"):
            st.json({method: result["provenance"] for method, result in report["methods"].items()})
        examples = report["examples"]
        if examples:
            st.subheader("검출 오류 예시")
            example = st.selectbox("이미지", examples, format_func=lambda r: f"{r['method']} · {r['id']} · FP {r['fp']} / FN {r['fn']}")
            st.image(str(path.parent / example["file"]), caption="초록색 정답 · 빨간색 예측", width="content")
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"비교 결과를 읽을 수 없습니다. {exc}")


def main():
    st.set_page_config(page_title="PCB AOI · 검사 결과", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<header class="app-header"><h1>PCB AOI · 검사 결과 대시보드</h1></header>', unsafe_allow_html=True)
    if st.sidebar.radio("화면", ["검사 결과", "모델 비교"]) == "모델 비교":
        show_comparison()
        return
    with st.sidebar:
        st.subheader("검사 결과")
        folders = sorted(p.name for p in OUTPUT_ROOT.glob("*")
                         if (p / "summary.json").is_file() and (p / "candidates.csv").is_file())
        if not folders:
            st.info("저장된 결함 추출 결과가 없습니다. 먼저 후보 추출을 실행하세요.")
            st.code("python tools/3-3_akaze_defect_candidates.py --split test", language="powershell")
            st.stop()
        newest = max(folders, key=lambda name: (OUTPUT_ROOT / name / "summary.json").stat().st_mtime_ns)
        default = folders.index(newest)
        name = st.selectbox("결과 폴더", folders, index=default, key="result_folder")
        if st.button("결과 새로고침", width="stretch"):
            cached_results.clear()
        root = OUTPUT_ROOT / name
        st.caption(str(root.relative_to(PROJECT_ROOT)))
    try:
        with st.spinner("검사 결과를 불러오는 중…"):
            summary, rows, candidates, issues = cached_results(str(root), (root / "summary.json").stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"결과를 읽을 수 없습니다. 검사 저장이 끝난 뒤 새로고침하세요. {exc}")
        st.stop()
    with st.sidebar:
        query = st.text_input("검사 ID 검색", key="search_id").strip()
        statuses = st.multiselect("검사 상태", list(RESULT_LABELS), format_func=RESULT_LABELS.get)
        types = sorted({c["type"] for c in candidates})
        chosen_types = st.multiselect("예측 종류", types, key=f"types_{name}")
        st.caption("종류 필터는 선택한 종류가 있는 이미지를 찾습니다. 통계에는 해당 이미지의 모든 후보가 포함됩니다.")
    type_ids = {c["id"] for c in candidates if c["type"] in chosen_types}
    filtered = [r for r in rows if (not query or query in r["id"])
                and (not statuses or r["status"] in statuses)
                and (not chosen_types or r["id"] in type_ids)]
    selected_ids = {r["id"] for r in filtered}
    filtered_candidates = [c for c in candidates if c["id"] in selected_ids]
    stats = summarize_rows(filtered)
    updated = datetime.fromtimestamp((root / "summary.json").stat().st_mtime, timezone(timedelta(hours=9)))
    st.caption(f"{name} · {summary.get('options', {}).get('split', 'all')} 범위 · "
               f"결과 파일 수정 시각 {updated:%Y-%m-%d %H:%M:%S} KST · 필터 {len(filtered):,} / 전체 {len(rows):,}장")
    metrics = st.columns(5)
    for col, label, value in zip(metrics,
        ("조회 이미지", "검사 완료", "후보 있음", "후보 없음", "결함 후보 합계"),
        (stats["total"], stats["processed"], stats["detected"], stats["clear"], stats["candidate_total"])):
        col.metric(label, f"{value:,}")
    rate = f"{stats['detection_rate']:.1%}" if stats["detection_rate"] is not None else "계산 불가"
    st.caption(f"후보 검출 이미지 비율 {rate} (검사 완료 이미지 기준) · 검사 제외 {stats['excluded']:,}장 · "
               f"결과 확인 필요 {stats['unavailable']:,}장. 후보 유무는 저장된 검출 결과 기준입니다.")
    if issues:
        with st.expander(f"결과 파일 확인 필요 · {len(issues)}건"):
            for issue in issues:
                st.write(issue)
    overview, detail, evaluation, analysis = st.tabs(["검사 현황", "이미지 상세", "평가 결과", "분석 보고서"])
    with overview:
        if not filtered:
            st.info("검색 조건에 해당하는 검사 결과가 없습니다.")
        else:
            chart, totals = st.columns([2, 1])
            counts = Counter(c["type"] for c in filtered_candidates)
            with chart:
                st.subheader("결함 종류별 후보 수")
                if counts:
                    chart_data = pd.DataFrame(counts.most_common(), columns=["종류", "후보 수"]).set_index("종류")
                    st.bar_chart(chart_data, color="#805B87", horizontal=True)
                else:
                    st.info("표시할 후보가 없습니다.")
            with totals:
                st.subheader("검사 상태")
                status_counts = Counter(RESULT_LABELS[r["status"]] for r in filtered)
                st.dataframe(pd.DataFrame(status_counts.items(), columns=["상태", "이미지 수"]),
                             hide_index=True, width="stretch")
            display_rows = pd.DataFrame([dict(검사_ID=r["id"], 상태=RESULT_LABELS[r["status"]],
                후보_수=r["candidate_count"], 예측_종류=r["types"],
                정합=REGISTRATION_LABELS.get(r["registration_status"], "미기록"),
                수동_판정=r["manual_judgment"], 제외_사유=r["error"]) for r in filtered])
            st.subheader("검사 목록")
            st.dataframe(display_rows, hide_index=True, width="stretch", height=360)
            st.download_button("조회 목록 CSV 다운로드", display_rows.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"{name}_results.csv", mime="text/csv")
    with detail:
        if filtered:
            by_id = {r["id"]: r for r in filtered}
            first_processed = next((i for i, r in enumerate(filtered)
                                    if r["status"] in ("detected", "clear")), 0)
            selected = st.selectbox("상세 검사 ID", list(by_id), index=first_processed,
                                    key=f"detail_{name}")
            show_details(by_id[selected], candidates, root, summary.get("options", {}))
        else:
            st.info("검색 조건을 변경하면 상세 이미지를 볼 수 있습니다.")
    with evaluation:
        st.caption("선택한 결과 폴더 전체의 저장된 정답 비교 평가입니다. 왼쪽 검색 필터는 이 지표에 적용되지 않습니다.")
        try:
            report = read_json(root / "evaluation.json")
            st.write(f"평가 포함 {report['evaluated_images']:,}장 · 평가 제외 {report['excluded_images']:,}장")
            cols = st.columns(3)
            for col, key, label in zip(cols, ("precision", "recall", "f1"), ("Precision", "Recall", "F1")):
                value = report.get(key)
                col.metric(label, f"{value:.2%}" if value is not None else "—")
            st.write(f"TP {report['tp']:,} · FP {report['fp']:,} · FN {report['fn']:,} · IoU {report['iou_threshold']}")
            if "classification" in report:
                st.subheader("종류까지 일치한 평가")
                class_rows = report["classification"]["per_class"]
                st.dataframe(pd.DataFrame(class_rows), hide_index=True, width="stretch")
            st.download_button("평가 JSON 다운로드", (root / "evaluation.json").read_bytes(),
                               file_name=f"{name}_evaluation.json", mime="application/json")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.info(f"저장된 평가 결과를 표시할 수 없습니다. {exc}")
    with analysis:
        show_report(root, summary, rows, filtered, candidates,
            {"검사 ID 검색": query, "검사 상태": ", ".join(RESULT_LABELS[s] for s in statuses),
             "예측 종류": ", ".join(chosen_types)}, issues)
    with st.expander("데이터 범위와 연동"):
        st.write("후보 추출 결과의 summary.json과 candidates.json을 조회합니다. PySide6에서 같은 형식으로 저장하면 결과를 공유할 수 있습니다.")
        st.write("현재 저장 형식에는 검사 시각·생산 LOT·설계 ID가 없습니다. 날짜별 검사 추이와 설계별 위치 누적 분석은 해당 필드가 추가된 뒤 연결합니다.")
        st.caption("검사 결과는 폴더별 최신 실행 결과입니다. 동일 경로를 덮어쓰면 이전 실행 이력은 보관되지 않습니다.")


if __name__ == "__main__":
    main()
