"""원본 검사 영상의 흰색 비율이 지정 비율을 초과하는 개수만 출력한다.

python tools/2-0_count_white_test_images.py
결과 파일은 저장하지 않는다. 기본 흰색 기준: 회색 밝기 128 이상.
조건에 맞는 이미지를 표시한다. 아무 키=다음, Q/Esc 또는 창 닫기=종료.
왼쪽은 같은 ID의 원본 temp, 오른쪽은 조건에 맞는 원본 test다.
정합 상태는 --aligned의 JSON/CSV에서 읽기만 하며 정합을 다시 실행하지 않는다.
지원 형식: ID별 JSON의 id/status 또는 image_id/status, 동일 열의 CSV.
이미지만 있고 판정 기록이 없으면 UNKNOWN으로 표시한다.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

import importlib
import sys

# 도구 파일 이름 앞에 번호(예: 0-1_)가 붙어 일반 import로는 불러올 수 없으므로, 파일 이름으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parent))
_make_warped = importlib.import_module("0-1_make_warped")
DEFAULT_DATA, PROJECT_ROOT, imread_gray = _make_warped.DEFAULT_DATA, _make_warped.PROJECT_ROOT, _make_warped.imread_gray


def read_alignment_statuses(root, selected_ids):
    """파일명만으로 성공을 추정하지 않고 저장된 코드 판정을 읽는다."""
    found = {}
    if not root.is_dir():
        print(f"정합 결과 경로 없음 (상태 UNKNOWN 표시): {root}", file=sys.stderr)
        return found

    def add(record, source, fallback_id=""):
        if not isinstance(record, dict):
            return
        image_id = str(record.get("id", record.get("image_id", fallback_id)))
        for suffix in ("_test.jpg", "_temp.jpg", "_test", "_temp"):
            image_id = image_id.removesuffix(suffix)
        status = str(record.get("status", "")).strip().lower()
        if image_id not in selected_ids or status not in ("ok", "review", "failed"):
            return
        found.setdefault(image_id, {}).setdefault(status, []).append(str(source))

    for path in sorted(root.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            fallback = path.parent.name if path.stem == "diagnosis" else path.stem
            if isinstance(data, list):
                for record in data:
                    add(record, path)
            else:
                add(data, path, fallback)
        except (OSError, ValueError) as exc:
            print(f"판정 JSON 읽기 실패: {path}: {exc}", file=sys.stderr)
    for path in sorted(root.rglob("*.csv")):
        # 사람의 수동 판단은 원래 정합 판정과 혼합하지 않는다.
        if path.name == "manual_reviews.csv":
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for record in csv.DictReader(handle):
                    add(record, path)
        except (OSError, ValueError, csv.Error) as exc:
            print(f"판정 CSV 읽기 실패: {path}: {exc}", file=sys.stderr)
    result = {}
    for image_id, statuses in found.items():
        if len(statuses) == 1:
            status = next(iter(statuses))
            result[image_id] = (status, statuses[status])
        else:
            # 여러 실험이 섞여 있으면 임의로 하나를 선택하지 않는다.
            result[image_id] = ("conflict", [source for sources in statuses.values() for source in sources])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--aligned", type=Path, default=PROJECT_ROOT / "dataset/PCBData_aligned",
                        help="정합 판정 JSON/CSV가 있는 결과 폴더 (흰색 비율 입력과 별개)")
    parser.add_argument("--percent", type=float, default=99.7,
                        help="흰색 비율이 이 퍼센트를 초과하면 집계")
    parser.add_argument("--white-threshold", type=int, default=128,
                        help="이 밝기 이상을 흰색으로 분류")
    args = parser.parse_args()
    if not math.isfinite(args.percent) or not 0 <= args.percent <= 100:
        parser.error("--percent는 0~100 범위여야 합니다")
    if not 0 <= args.white_threshold <= 255:
        parser.error("--white-threshold는 0~255 범위여야 합니다")
    paths = sorted(args.data.rglob("*_test.jpg"))
    if not paths:
        parser.error("원본 *_test.jpg 파일이 없습니다")
    count = 0
    selected = []
    for path in paths:
        try:
            image = imread_gray(path)
        except Exception as exc:
            # 읽지 못한 파일을 조용히 제외해 전체 개수를 오해하지 않도록 중단한다.
            print(f"이미지 읽기 실패: {path}: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        white_pixels = int((image >= args.white_threshold).sum())
        if white_pixels * 100 > args.percent * image.size:
            count += 1
            selected.append((path, white_pixels / image.size * 100))
    print(f"전체 원본 검사 이미지: {len(paths)}장")
    print(f"흰색 기준: 밝기 {args.white_threshold} 이상")
    print(f"흰색 비율 {args.percent}% 초과: {count}장")
    if not selected:
        return
    statuses = read_alignment_statuses(args.aligned,
                                       {p.name.removesuffix("_test.jpg") for p, _ in selected})
    status_labels = {"ok": "OK (success)", "review": "REVIEW (check needed)",
                     "failed": "FAILED", "unknown": "UNKNOWN (no status record)",
                     "conflict": "UNKNOWN (conflicting records)"}
    status_colors = {"ok": (55, 120, 35), "review": (0, 110, 200),
                     "failed": (35, 35, 190), "unknown": (85, 85, 85), "conflict": (85, 85, 85)}
    window = "White ratio selection - any key: next / Q, Esc: quit"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 680)
    try:
        for index, (path, percent) in enumerate(selected, 1):
            print(f"[{index}/{count}] {path.name}: 흰색 {percent:.6f}%", flush=True)
            temp_path = path.with_name(path.name.removesuffix("_test.jpg") + "_temp.jpg")
            test = imread_gray(path)
            try:
                temp = imread_gray(temp_path)
            except (OSError, cv2.error) as exc:
                print(f"짝 템플릿 읽기 실패: {temp_path}: {exc}", file=sys.stderr)
                continue
            image_id = path.name.removesuffix("_test.jpg")
            status, sources = statuses.get(image_id, ("unknown", []))
            print(f"  정합 상태: {status_labels[status]} / 근거: {sources or '판정 정보 없음'}", flush=True)
            header_height = 80
            canvas = np.full((max(temp.shape[0], test.shape[0]) + header_height,
                              temp.shape[1] + test.shape[1] + 2, 3), 230, np.uint8)
            canvas[header_height:header_height+temp.shape[0], :temp.shape[1]] = cv2.cvtColor(temp, cv2.COLOR_GRAY2BGR)
            x_offset = temp.shape[1] + 2
            canvas[header_height:header_height+test.shape[0], x_offset:] = cv2.cvtColor(test, cv2.COLOR_GRAY2BGR)
            cv2.putText(canvas, f"TEMP: {temp_path.name}", (10, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"TEST: {path.name}", (x_offset+10, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Alignment: " + status_labels[status], (10, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_colors[status], 2, cv2.LINE_AA)
            cv2.setWindowTitle(window, f"[{index}/{count}] {path.stem} | test white {percent:.6f}% | left TEMP / right TEST | Q: quit")
            cv2.imshow(window, canvas)
            # 짧게 폴링해 제목 표시줄의 닫기 버튼도 감지한다.
            while True:
                key = cv2.waitKey(50)
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return
                if key != -1:
                    if key & 0xFF in (27, ord("q"), ord("Q")):
                        return
                    break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
