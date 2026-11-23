"""저장된 YOLO 재분할 시스템의 검사 결과 화면."""

from collections import Counter
import importlib.util
from pathlib import Path

import pandas as pd
import streamlit as st

spec = importlib.util.spec_from_file_location("yolo_gallery", Path(__file__).with_name("yolo_resplit_experiment") / "3_sample_gallery.py")
gallery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gallery)
read_json, CLASS_NAMES = gallery.read_json, gallery.CLASS_NAMES
MODEL_LABELS = {"aligned": "정방향 모델", "warped": "예비 모델"}
CSS = """<style>
[data-testid="stApp"] {
    background:radial-gradient(ellipse at 100% 0%,#eee7f5 0%,transparent 45%),
               radial-gradient(ellipse at 0% 20%,#fbeef2 0%,transparent 40%),#faf9fc;
    color:#342d40;
}
[data-testid="stHeader"] {background:rgba(250,249,252,.75);backdrop-filter:blur(16px)}
[data-testid="stMainBlockContainer"] {
    max-width:1680px;padding:2rem clamp(1.25rem,3vw,3rem) 4rem;
}
.yolo-hero {
    background:linear-gradient(115deg,#d98ca7 0%,#b582ac 46%,#80629f 100%);
    padding:clamp(26px,3.5vw,48px);border-radius:22px;margin:4px 0 30px;
    box-shadow:0 12px 36px rgba(117,79,136,.16);border:1px solid rgba(255,255,255,.3);
}
.yolo-hero h1 {
    color:#fff!important;margin:0!important;padding:0!important;
    font-size:clamp(25px,2.7vw,38px)!important;font-weight:750;letter-spacing:-1px;line-height:1.35;
}
.yolo-hero p {color:rgba(255,255,255,.88)!important;margin:12px 0 0;font-size:15px}
[data-testid="stSidebar"] {
    background:linear-gradient(155deg,rgba(235,169,192,.34),rgba(164,137,194,.28));
    border-right:1px solid rgba(154,117,171,.16);backdrop-filter:blur(18px);
}
[data-testid="stSidebarContent"] {padding-top:1.25rem}
[data-testid="stSidebar"] h3 {color:#755683;letter-spacing:-.5px}
[data-testid="stSidebar"] [data-baseweb="select"]>div,
[data-testid="stSidebar"] [data-baseweb="input"] {
    background:rgba(255,255,255,.78);border-color:rgba(154,117,171,.22);border-radius:10px;
}
[data-testid="stMetric"] {
    background:rgba(255,255,255,.85);border:1px solid #ebe3ef;border-radius:16px;
    padding:20px 22px;box-shadow:0 5px 20px rgba(82,55,103,.04);
}
[data-testid="stMetricLabel"] {color:#81748c;font-size:13px}
[data-testid="stMetricValue"] {color:#805b91;font-weight:700;letter-spacing:-1px}
[data-testid="stCaptionContainer"] {color:#80748a}
[data-testid="stTabs"] [role="tablist"] {gap:8px;border-bottom:1px solid #e9e0ee;margin-top:20px}
[data-testid="stTabs"] [role="tab"] {padding:12px 20px;border-radius:12px 12px 0 0;color:#80718c}
[data-testid="stTabs"] [aria-selected="true"] {background:#eee5f3;color:#79558e!important;font-weight:700}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background:#b785b4}
[data-testid="stDataFrame"] {border:1px solid #e9e1ee;border-radius:12px;overflow:hidden}
[data-testid="stDownloadButton"] button,[data-testid="stSidebar"] button[kind="secondary"] {
    background:rgba(255,255,255,.8);color:#79558e;border:1px solid #ddcde5;border-radius:10px;
}
[data-testid="stDownloadButton"] button:hover,[data-testid="stSidebar"] button[kind="secondary"]:hover {
    background:#f2e8f5;border-color:#b88ebf;color:#664078;
}
figure {margin:0;border:1px solid #e9e1ee;border-radius:14px;background:white;overflow:hidden}
figure img {width:100%;height:auto}figcaption {font-weight:600;padding:14px;color:#795b89}
</style>"""


@st.cache_data(ttl=30, show_spinner=False)
def load_results(run, modified):
    run = Path(run)
    summary = read_json(run / "summary.json")
    manifests = {name: gallery.system.load_evaluation_manifest(summary["inputs"][name]["manifest"])
                 for name in ("warped", "aligned")}
    for name, manifest in manifests.items():
        if manifest["dataset_hash"] != summary["dataset_hashes"][name]:
            raise ValueError(f"평가 당시 manifest와 다릅니다: {name}")
    gallery.system.check_pair(manifests["warped"], manifests["aligned"])
    images = read_json(run / "routed_predictions.json")["images"]
    per_image = read_json(run / "per_image.json")
    source = summary["sources"]["aligned"]
    if gallery.file_hash(source["path"]) != source["sha256"]:
        raise ValueError("평가 이후 aligned 예측이 변경됐습니다")
    bundle = read_json(source["path"])
    gallery.validate_predictions(bundle, manifests["aligned"])
    return summary, manifests, images, per_image, {r["id"]: r for r in bundle["images"]}


def show_detail(item, records, aligned_records, aligned_predictions, dataset_root, confidence):
    record = records[item["id"]]
    st.caption(f'초록: 정답 / 빨강: 예측과 confidence · 배정 이유: {item["reason"]}')
    warped_path = dataset_root / "warped_inverse_H" / record["image"]
    columns = st.columns(3)
    try:
        with columns[0]:
            st.markdown(gallery.panel(warped_path, record, [], "① 틀어진 원본 · 정답"), unsafe_allow_html=True)
        with columns[1]:
            if item["model"] == "aligned":
                aligned = aligned_records[item["id"]]
                boxes = [b for b in aligned_predictions[item["id"]]["predictions"] if b["score"] >= confidence]
                st.markdown(gallery.aligned_panel(dataset_root / "aligned_H" / aligned["image"], aligned,
                            warped_path, record, boxes), unsafe_allow_html=True)
            else:
                st.info("예비 모델 사용: 틀어진 원본을 직접 검사했습니다.")
        with columns[2]:
            st.markdown(gallery.panel(warped_path, record, item["predictions"], "③ 최종 예측 · 틀어진 좌표"), unsafe_allow_html=True)
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f"이미지를 표시할 수 없습니다. 데이터셋 경로를 확인하세요. {exc}")
    st.dataframe(pd.DataFrame([dict(종류=CLASS_NAMES[b["class_id"]], confidence=b["score"], bbox=b["bbox"])
                              for b in item["predictions"]]), hide_index=True, width="stretch")


def show(root):
    root = Path(root)
    st.set_page_config(page_title="PCB AOI · YOLO 검사 결과", layout="wide")
    st.markdown(CSS + '<header class="yolo-hero"><h1>PCB AOI · YOLO 검사 결과</h1><p>이미지별 검출 결과와 결함 유형을 한눈에 확인하세요.</p></header>', unsafe_allow_html=True)
    runs = sorted(p.parent for p in (root / "outputs/yolo_resplit_experiment").glob("system_*/summary.json")
                  if (p.parent / "routed_predictions.json").is_file())
    if not runs:
        st.info("저장된 YOLO 시스템 검사 결과가 없습니다. 시스템 평가를 먼저 실행하세요.")
        st.code("python tools/yolo_resplit_experiment/2_evaluate_system.py --help")
        return
    st.sidebar.subheader("검사 결과")
    run = st.sidebar.selectbox("YOLO 결과 폴더", runs, index=len(runs)-1, format_func=lambda p: p.name)
    if st.sidebar.button("결과 새로고침"):
        load_results.clear()
    dataset_root = Path(st.sidebar.text_input("이미지 데이터셋 경로", str(root / "dataset/DeepPCB-resplit")))
    try:
        summary, manifests, images, per_image, aligned_predictions = load_results(str(run), (run / "summary.json").stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"YOLO 결과를 읽을 수 없습니다. {exc}")
        return
    split = st.sidebar.selectbox("데이터 범위", ["test", "val"])
    iou = st.sidebar.selectbox("평가 IoU", ["0.3", "0.5"])
    query = st.sidebar.text_input("검사 ID 검색").strip()
    method = st.sidebar.selectbox("사용 모델", ["전체", *MODEL_LABELS.values()])
    error_only = st.sidebar.checkbox("오검출·미검출만")
    short_only = st.sidebar.checkbox("short 포함만")
    records = {r["id"]: r for r in manifests["warped"]["records"]}
    aligned_records = {r["id"]: r for r in manifests["aligned"]["records"]}
    scores = {r["id"]: r for r in per_image if r["split"] == split and r["method"] == "system" and str(r["iou"]) == iou}
    selected = [r for r in images if r["split"] == split and (not query or query in r["id"])
                and (method == "전체" or MODEL_LABELS[r["model"]] == method)
                and (not error_only or scores[r["id"]]["fp"] + scores[r["id"]]["fn"] > 0)
                and (not short_only or any(b["class_id"] == CLASS_NAMES.index("short")
                    for b in records[r["id"]]["truth"] + r["predictions"]))]
    stats = summary["results"][split]
    metrics = stats["scores"]["system"][iou]["classification"]
    for column, label, value in zip(st.columns(5), ("전체 F1", "Precision", "Recall", "전체 이미지", "조회 이미지"),
        (f'{metrics["f1"]:.4f}', f'{metrics["precision"]:.4f}', f'{metrics["recall"]:.4f}', stats["images"], len(selected))):
        column.metric(label, value)
    st.caption(f'{split} 전체 성능 · IoU {iou} · confidence {summary["confidence"]} · 정방향 {stats["routes"].get("aligned", 0)}장 / 예비 {stats["routes"].get("warped", 0)}장')
    st.caption("저장된 YOLO11s 시스템 결과입니다. 검색 필터는 조회 목록에 적용되며 상단 성능과 평가 표는 선택한 val/test 전체 기준입니다. 학습·추론은 실행하지 않습니다.")
    overview, detail, evaluation = st.tabs(["검사 현황", "이미지 상세", "평가 결과"])
    with overview:
        table = pd.DataFrame([dict(검사_ID=r["id"], 사용_모델=MODEL_LABELS[r["model"]], 상태=r["status"],
            예측_수=len(r["predictions"]), TP=scores[r["id"]]["tp"], FP=scores[r["id"]]["fp"], FN=scores[r["id"]]["fn"])
            for r in selected])
        st.dataframe(table, hide_index=True, width="stretch")
        if not table.empty:
            st.download_button("검사 목록 CSV 다운로드", table.to_csv(index=False).encode("utf-8-sig"), file_name="yolo_inspection.csv", mime="text/csv")
        counts = Counter(CLASS_NAMES[b["class_id"]] for r in selected for b in r["predictions"])
        if counts:
            st.vega_lite_chart(pd.DataFrame(counts.items(), columns=["결함", "예측 수"]), {
                "height": 290,
                "mark": {"type": "bar", "cornerRadiusTopLeft": 7, "cornerRadiusTopRight": 7,
                         "color": {"gradient": "linear", "x1": 0, "y1": 1, "x2": 0, "y2": 0,
                                   "stops": [{"offset": 0, "color": "#e6a0ba"}, {"offset": 1, "color": "#8c69ae"}]}},
                "encoding": {"x": {"field": "결함", "type": "nominal", "sort": None,
                                   "axis": {"labelAngle": 0, "title": None}},
                             "y": {"field": "예측 수", "type": "quantitative", "title": "예측 수"},
                             "tooltip": [{"field": "결함"}, {"field": "예측 수", "type": "quantitative"}]},
                "config": {"background": "transparent", "view": {"stroke": None},
                           "axis": {"domain": False, "ticks": False, "gridColor": "#eee7f2",
                                    "labelColor": "#83748f", "titleColor": "#83748f", "labelPadding": 12}}
            }, width="stretch", theme=None)
    with detail:
        if not selected:
            st.info("검색 조건에 해당하는 이미지가 없습니다.")
        else:
            item = st.selectbox("이미지 ID", selected, format_func=lambda r: f'{r["id"]} · {MODEL_LABELS[r["model"]]}')
            show_detail(item, records, aligned_records, aligned_predictions, dataset_root, summary["confidence"])
    with evaluation:
        st.subheader(f"{split} 전체 평가 · IoU {iou}")
        st.dataframe(pd.DataFrame([metrics]).drop(columns=["per_class"], errors="ignore"), hide_index=True, width="stretch")
        st.subheader("결함 종류별 성능")
        st.dataframe(pd.DataFrame(stats["scores"]["system"][iou]["per_class"]), hide_index=True, width="stretch")
        st.download_button("전체 평가 JSON 다운로드", (run / "summary.json").read_bytes(), file_name="yolo_evaluation.json", mime="application/json")
