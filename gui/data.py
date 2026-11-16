"""대시보드 데이터 위치와 기록 읽기 (경로·JSON·CSV만 다루고 영상 처리는 하지 않는다)."""

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 실행 시각별 결과 폴더 고르기는 3-x 스크립트와 같은 tools/run_paths.py를 쓴다.
sys.path.insert(0, str(PROJECT_ROOT / "tools"))
import run_paths  # noqa: E402
DEFAULT_DATA_ROOT = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dashboard"

REGISTRATION_DIR = Path("akaze_inspection/registration_test")
DEFECTS_DIR = Path("akaze_inspection/defects_test_classified")
DEFECTS_RUN_BASE = Path("akaze_inspection/defects_test")   # 3-3 --split test 실행별 폴더 이름의 앞부분
CLASSIFIER_PATH = Path("akaze_inspection/classifier/model.yml")
COMPARE_CSV = Path("akaze_failure_compare.csv")
BEST_JSON = Path("akaze_inspection/comparison/best.json")
STATUS_ORDER = ("ok", "review", "failed")
# 다른 컴퓨터에서 저장된 절대 경로를 데이터 폴더 기준으로 바꿀 때 쓰는 기준 폴더 이름
ANCHORS = ("akaze_inspection", "DeepPCB", "warped_persp0")

# 정합 상태 폴더 → 배지와 같은 문구 (집계 전 목록 표시용)
STATUS_TEXT = {"ok": "정합 양호", "review": "검토 필요", "failed": "정합 실패"}
STATUS_STATE = {"ok": "ok", "review": "review", "failed": "failed"}

# 검사 이미지 필터: (표시 이름, 조건 키)
FILTERS = [("전체", None), ("정합 양호", "ok"), ("검토 필요", "review"), ("정합 실패", "failed"),
           ("오검출·미검출 있음", "suspect")]

# best.json selection_rule 항목 → 한국어
SELECTION_RULE_KO = {"min ok_over_10px": "양호 중 10px 초과 최소", "max ok_under_3px": "양호 중 3px 이하 최대",
                     "min failed": "실패 최소", "min enabled options": "켜는 옵션 최소"}

# 1.9 결함 종류 한글 이름
KIND_KO = {"open": "단선", "short": "합선", "mousebite": "마우스바이트",
           "spur": "돌기", "copper": "잔동", "pin-hole": "핀홀"}

# 정합 비교 표에 보여줄 열: (CSV 열, 표 제목, 형식)
COMPARE_COLUMNS = [
    ("setting", "설정", "text"),
    ("threshold", "threshold", "text"),
    ("ratio", "ratio", "text"),
    ("ok", "양호", "int"),
    ("review", "검토", "int"),
    ("failed", "실패", "int"),
    ("ok_rate", "양호\n비율", "percent"),
    ("ok_under_3px", "양호 중\n3px 이하", "int"),
    ("ok_grid_error_mean_px", "양호 평균\n오차(px)", "float2"),
    ("ok_over_10px", "양호 중\n10px 초과", "int"),
    ("time_mean_ms", "평균\n시간(ms)", "float1"),
    ("failed_to_ok", "실패→\n양호", "int"),
    ("new_good", "새로\n좋아짐", "int"),
    ("new_bad", "새로\n나빠짐", "int"),
    ("net_good_gain", "순이득", "int"),
]


@dataclass(frozen=True)
class Sample:
    id: str
    status: str
    folder: Path


def kind_text(candidate):
    name = candidate.get("class_name")
    if not name:
        return "-"
    return f"{name} ({KIND_KO.get(name, name)})"


def local_path(value, root):
    # 팀원 컴퓨터의 절대 경로를 현재 데이터 폴더 아래 경로로 바꾼다.
    if not value:
        return None
    path = Path(value)
    if path.exists():
        return path
    parts = str(value).replace("\\", "/").split("/")
    for anchor in ANCHORS:
        if anchor in parts:
            return Path(root).joinpath(*parts[parts.index(anchor):])
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _latest_run(base):
    # 3-2·3-3은 실행마다 '<이름>_YYYYMMDD_HHMMSS_ffffff' 폴더를 새로 만든다(tools/run_paths.py).
    # 그중 가장 최근에 끝난 실행을 고르고, 없으면 None.
    try:
        found = run_paths.latest_run(base)
    except OSError:
        return None
    return found if found != Path(base) else None


def registration_dir(root):
    """test 정합 결과 폴더: 실행 시각별 최신 완료 결과 → 없으면 고정 폴더(registration_test)."""
    base = Path(root) / REGISTRATION_DIR
    return _latest_run(base) or base


def defects_dir(root):
    """test 결함 추출 결과 폴더: 실행 시각별 최신 완료 결과(defects_test_…) → 없으면 분류 결과 고정 폴더."""
    return _latest_run(Path(root) / DEFECTS_RUN_BASE) or Path(root) / DEFECTS_DIR


def list_samples(root):
    samples = []
    base = registration_dir(root)
    for status in STATUS_ORDER:
        folder = base / status
        if folder.is_dir():
            samples += [Sample(d.name, status, d) for d in folder.iterdir() if (d / "diagnosis.json").is_file()]
    return sorted(samples, key=lambda s: s.id)


def read_reviews(root):
    path = registration_dir(root) / "manual_reviews.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {(row["status"], row["id"]): row["judgment"] for row in csv.DictReader(handle)}


def read_record(root, sample):
    # 정합 진단 기록을 읽고 경로를 현재 데이터 폴더 기준으로 바꾼다.
    record = read_json(sample.folder / "diagnosis.json")
    for key in ("reference_path", "label_path", "moving_path"):
        if record.get(key):
            record[key] = str(local_path(record[key], root))
    config = dict(record.get("config") or {})
    if config.get("data"):
        config["data"] = str(local_path(config["data"], root))
    record["config"] = config
    return record


def gt_label_path(record):
    # DeepPCB 정답 라벨(temp 좌표) 위치
    label_path = record.get("label_path")
    if not label_path or not Path(label_path).is_file():
        return None
    label = read_json(label_path)
    path = Path(record["config"].get("data", "")) / label["src_label"]
    return path if path.is_file() else None


def stored_defects(root, sample_id):
    path = defects_dir(root) / sample_id / "candidates.json"
    if not path.is_file():
        return None
    result = read_json(path)
    result["inspection_image_path"] = str(local_path(result.get("inspection_image_path"), root) or "")
    result["diff_path"] = str(path.parent / "diff.png")
    return result


def registration_badge(record, judgment):
    # 정합 결과 배지: (문구, 상태, 보조 설명)
    reason = record.get("reason") or record.get("alignment_reason")
    if judgment is not None:
        # 수동 판정 값(정합 양호/정합 불량)을 규칙 1.7의 배지 문구로 바꾼다.
        badge = {"정합 양호": ("정합 양호", "ok"), "정합 불량": ("정합 실패", "failed")}
        text, state = badge.get(judgment, ("검토 필요", "review"))
        return text, state, "수동 판정"
    if record.get("status") == "ok":
        if record.get("white_forced_ok"):
            return "정합 양호 (흰 바탕)", "ok", None
        if record.get("alignment_status", "ok") == "ok":
            return "정합 양호", "ok", None
        return "검토 필요", "review", reason
    if record.get("status") == "review":
        return "검토 필요", "review", reason
    return "정합 실패", "failed", reason


def classifier_path(root, default):
    # 데이터 폴더의 분류 모델을 먼저 쓰고, 없으면 3-3 기본 경로를 쓴다.
    path = Path(root) / CLASSIFIER_PATH
    return path if path.is_file() else Path(default)


def load_compare(root):
    # akaze_failure_compare.csv와 채택 설정(best.json)을 읽는다.
    path = Path(root) / COMPARE_CSV
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    best_path = Path(root) / BEST_JSON
    adopted, rule = None, None
    if best_path.is_file():
        best = read_json(best_path)
        if best.get("selection_rule"):
            rule = " → ".join(SELECTION_RULE_KO.get(p.strip(), p.strip()) for p in best["selection_rule"].split(","))
        for index, row in enumerate(rows):
            try:
                same = all(abs(float(row[key]) - float(best[key])) < 1e-9
                           for key in ("threshold", "ratio", "nfeatures") if key in best)
            except (KeyError, ValueError, TypeError):
                same = False
            if same and str(row.get("bidirectional_ratio")) == str(best.get("bidirectional_ratio")):
                adopted = index
                break
    return dict(path=path, rows=rows, adopted=adopted, rule=rule)


def format_value(value, kind):
    if value in (None, ""):
        return "-"
    try:
        if kind == "int":
            return f"{int(float(value)):,}"
        if kind == "percent":
            return f"{float(value) * 100:.1f}%"
        if kind == "float1":
            return f"{float(value):.1f}"
        if kind == "float2":
            return f"{float(value):.2f}"
    except ValueError:
        pass
    return str(value)
