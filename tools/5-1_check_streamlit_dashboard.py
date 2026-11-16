"""실행 명령은 python tools/5-1_check_streamlit_dashboard.py 이다."""

import importlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

# 5-x 파일 이름이 숫자로 시작해 일반 import로는 불러올 수 없으므로, 파일 이름으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parent))
_results = importlib.import_module("5-3_inspection_results")
_report = importlib.import_module("5-2_inspection_report")
PROJECT_ROOT, load_results, summarize_rows = _results.PROJECT_ROOT, _results.load_results, _results.summarize_rows
build_report, save_report = _report.build_report, _report.save_report


def check_loading():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        records = [dict(id="detected", status="processed"), dict(id="clear", status="processed"),
                   dict(id="skipped", status="skipped", error="정합 실패"),
                   dict(id="missing", status="processed")]
        (root / "summary.json").write_text(json.dumps(dict(total=4, records=records)), encoding="utf-8")
        for name, candidates in (("detected", [dict(bbox=[1, 2, 3, 4], class_name="open")]), ("clear", [])):
            sample = root / name
            sample.mkdir()
            result = dict(id=name, status="processed", candidate_count=len(candidates), candidates=candidates)
            (sample / "candidates.json").write_text(json.dumps(result), encoding="utf-8")
        _, rows, candidates, issues = load_results(root)
        stats = summarize_rows(rows)
        assert stats == dict(total=4, processed=2, detected=1, clear=1, excluded=1,
                             unavailable=1, candidate_total=1, detection_rate=.5)
        assert candidates[0]["type"] == "단선" and len(issues) == 1
        assert summarize_rows([])["detection_rate"] is None
        assert rows[-1]["candidate_count"] is None
        result["candidates"] = [dict(bbox=[3, 2, 1, 4])]
        result["candidate_count"] = 1
        (root / "clear/candidates.json").write_text(json.dumps(result), encoding="utf-8")
        assert load_results(root)[1][1]["status"] == "unavailable"


def check_app():
    app = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception, [e.message for e in app.exception]
    if not app.selectbox:
        assert any("저장된 결함 추출 결과가 없습니다" in info.value for info in app.info)
        return
    folder = app.selectbox(key="result_folder").value
    _, rows, _, _ = load_results(PROJECT_ROOT / "outputs/akaze_inspection" / folder)
    assert app.metric[0].value == f"{len(rows):,}"
    app.text_input(key="search_id").set_value("__no_matching_id__").run()
    assert not app.exception and app.metric[0].value == "0"
    app.text_input(key="search_id").set_value(rows[0]["id"]).run()
    assert not app.exception and app.metric[0].value == "1"
    app.text_input(key="search_id").set_value("")
    app.multiselect[0].set_value(["skipped"]).run()
    assert not app.exception
    assert app.metric[0].value == f"{sum(r['status'] == 'skipped' for r in rows):,}"
    app.multiselect[0].set_value([]).run()
    for folder in app.selectbox(key="result_folder").options:
        app.selectbox(key="result_folder").select(folder).run()
        assert not app.exception, [e.message for e in app.exception]
    folder = app.selectbox(key="result_folder").value
    _, rows, _, _ = load_results(PROJECT_ROOT / "outputs/akaze_inspection" / folder)
    app.text_input(key="search_id").set_value(rows[0]["id"]).run()
    app.button(key="generate_report").click().run()
    assert not app.exception
    html = app.session_state["analysis_report"]["html"]
    assert rows[0]["id"] in html and "<h1>PCB 검사 분석 보고서</h1>" in html
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "outputs") as temporary:
        with patch.object(_report, "save_report", side_effect=lambda content, directory: save_report(content, temporary)):
            app.button(key="save_report").click().run()
        assert not app.exception
        saved = list(Path(temporary).glob("*.html"))
        assert len(saved) == 1 and saved[0].read_text(encoding="utf-8") == html
    app.text_input(key="search_id").set_value("__no_matching_id__").run()
    assert app.button(key="generate_report").disabled
    assert not any(b.key == "save_report" for b in app.button)


def check_report():
    now = datetime(2026, 11, 13, tzinfo=timezone.utc)
    rows = [dict(id="one", status="detected", candidate_count=2, types="단선", error=""),
            dict(id="two", status="skipped", candidate_count=None, types="", error="<script>bad</script>")]
    candidates = [dict(id="one", type="단선"), dict(id="one", type="단선")]
    evaluation = dict(images=[dict(id="one", candidate_count=2, tp=1, fp=1, fn=3),
                              dict(id="outside", candidate_count=99, tp=99, fp=0, fn=0)])
    args = dict(title="<script>title</script>", source_name="test", summary={}, rows=rows,
                candidates=candidates, filters={"보고서 범위": "현재 조회 조건"}, source_modified=now,
                generated_at=now, evaluation=evaluation)
    html = build_report(**args)
    assert "<script>" not in html and "&lt;script&gt;title&lt;/script&gt;" in html
    assert "50.00%" in html and "25.00%" in html and "33.33%" in html
    assert "outside" not in html
    with tempfile.TemporaryDirectory() as temporary:
        first, second = save_report(html, temporary), save_report(html, temporary)
        assert first != second and first.read_text(encoding="utf-8") == html
    args["evaluation"] = None
    assert "사용할 수 있는 정답 비교 평가가 없다" in build_report(**args)
    args["evaluation"] = dict(images=[dict(id="one", candidate_count=99, tp=1, fp=1, fn=3)])
    assert "평가 파일과 현재 후보 수가 다릅니다" in build_report(**args)
    args["rows"] = []
    try:
        build_report(**args)
    except ValueError:
        pass
    else:
        raise AssertionError("빈 조회 결과로 보고서가 생성되었습니다.")


if __name__ == "__main__":
    check_loading()
    check_report()
    check_app()
    print("Streamlit 결과 집계·검색·필터·보고서 생성·저장 검증 통과")
