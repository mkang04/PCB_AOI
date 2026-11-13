"""
DeepPCB 불량 찾기 연습 도구 (Label Quiz)

템플릿(정상) 이미지와 테스트 이미지를 나란히 보고, 테스트 이미지에서 불량을 찾아
직접 박스를 그린 뒤 정답과 비교해 채점받는 데스크톱 프로그램(PySide6)입니다.

구성
  - 화면: label_quiz_ui/index.html 을 PySide6 창(QWebEngineView) 안에 띄움
  - 이 파일: 창 실행 + 이미지 제공과 채점을 맡는 내부 로컬 서버 (외부에서는 접속 불가)

채점 기준은 DeepPCB 공식 평가와 같습니다.
  - 내 박스와 정답 박스의 IoU(겹치는 정도)가 0.33보다 크고 종류까지 같으면 정답
  - 점수 = F-score x 100  (P = 맞힌 수 / 내가 그린 수, R = 맞힌 수 / 정답 수)

실행 (Anaconda Prompt, 프로젝트 폴더에서):
  conda activate pcb_aoi
  python tools/0-2_label_quiz.py
  python tools/0-2_label_quiz.py --seed 7     # 문제 순서 고정
종료: 창 닫기
"""

import argparse
import csv
import json
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QMainWindow

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "dataset" / "DeepPCB" / "PCBData"
UI_DIR = Path(__file__).resolve().parent / "label_quiz_ui"
LOG_PATH = PROJECT_ROOT / "outputs" / "label_quiz_log.csv"
SPLITS = ("trainval", "test")

# 불량 종류 설명 (DeepPCB 이미지는 이진화되어 검은색 = 구리 배선, 흰색 = 기판 바탕)
CLASSES = [
    {
        "id": 1, "name": "open", "ko": "단선", "color": "#f472b6",
        "summary": "이어져야 할 배선이 끊어짐",
        "what": "구리 배선(전기가 흐르는 길)이 중간에서 완전히 끊어진 불량입니다.",
        "look": "검은 선 중간에 흰 틈이 생겨 선이 두 토막으로 나뉩니다. 템플릿에서는 이어져 있던 선입니다.",
        "why": "전기가 흐르지 못해 회로가 동작하지 않습니다. 가장 치명적인 불량 중 하나입니다.",
        "confuse": "가장자리만 파이고 선이 아직 이어져 있으면 → mousebite",
    },
    {
        "id": 2, "name": "short", "ko": "합선", "color": "#eab308",
        "summary": "떨어져야 할 배선끼리 붙음",
        "what": "서로 떨어져 있어야 할 두 배선이나 패드가 구리로 연결된 불량입니다.",
        "look": "두 검은 선 사이를 검은 다리가 이어 줍니다. 템플릿에서는 흰 간격이 있던 곳입니다.",
        "why": "다른 신호끼리 섞이거나 전류가 엉뚱한 곳으로 흘러 부품이 고장 날 수 있습니다.",
        "confuse": "튀어나왔지만 다른 선에 닿지 않았으면 → spur / 어디에도 붙지 않은 조각이면 → copper",
    },
    {
        "id": 3, "name": "mousebite", "ko": "마우스바이트", "color": "#60a5fa",
        "summary": "배선 가장자리가 파임",
        "what": "배선 가장자리가 쥐가 갉아먹은 것처럼 움푹 파인 불량입니다.",
        "look": "검은 선의 테두리에 흰 홈이 생깁니다. 선은 가늘어졌지만 아직 이어져 있습니다.",
        "why": "선이 가늘어진 곳에 전류와 열이 몰려, 나중에 끊어질(단선) 위험이 커집니다.",
        "confuse": "완전히 끊어졌으면 → open / 테두리가 아니라 구리 안쪽에 난 구멍이면 → pin-hole",
    },
    {
        "id": 4, "name": "spur", "ko": "스퍼(돌기)", "color": "#fb923c",
        "summary": "배선에서 가시처럼 튀어나옴",
        "what": "배선 가장자리에서 구리가 가시나 돌기처럼 삐져나온 불량입니다.",
        "look": "검은 선 옆에 뾰족한 검은 돌기가 붙어 있습니다. 템플릿에는 없는 모양입니다.",
        "why": "옆 배선과의 간격이 좁아져 합선 위험이 생기고, 신호 품질이 나빠질 수 있습니다.",
        "confuse": "돌기가 다른 선에 닿았으면 → short / 선과 떨어져 따로 있는 덩어리면 → copper",
    },
    {
        "id": 5, "name": "copper", "ko": "잔동", "color": "#a78bfa",
        "summary": "없어야 할 곳에 구리가 남음",
        "what": "구리가 없어야 할 빈 자리에 구리 조각이 남아 있는 불량입니다. (spurious copper)",
        "look": "흰 바탕 위에 어느 선과도 붙지 않은 검은 점이나 덩어리가 있습니다.",
        "why": "주변 배선과 닿으면 합선이 되고, 떨어져 나가 다른 곳에 붙을 수도 있습니다.",
        "confuse": "배선에 붙어서 튀어나와 있으면 → spur / 두 선을 이어 주면 → short",
    },
    {
        "id": 6, "name": "pin-hole", "ko": "핀홀", "color": "#2dd4bf",
        "summary": "구리 면에 작은 구멍",
        "what": "구리 면(배선·패드) 안쪽에 바늘로 찌른 듯한 작은 구멍이 생긴 불량입니다.",
        "look": "검은 영역 안쪽에 작은 흰 점이 있습니다. 테두리가 아닌 안쪽에 있습니다.",
        "why": "구리가 얇아져 전류가 약해지고, 구멍이 크면 단선으로 이어질 수 있습니다.",
        "confuse": "구멍이 선 테두리에 걸쳐 있으면 → mousebite",
    },
]


# ---------------------------------------------------------------- 데이터
def imread_gray(path):
    # cv2.imread는 한글 경로를 못 읽어서 imdecode 사용
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def load_pairs(root, split):
    """split 목록 파일(trainval.txt / test.txt)을 읽어 (id, 템플릿, 테스트, 정답) 목록을 만든다."""
    list_file = root / f"{split}.txt"
    if not list_file.exists():
        raise SystemExit(f"목록 파일이 없습니다: {list_file}\n dataset/DeepPCB 를 먼저 받아 주세요.")

    pairs = []
    for line in list_file.read_text().splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        img_rel, label_rel = parts
        stem = img_rel[: -len(".jpg")]  # 예: group00041/00041/00041000
        temp = root / f"{stem}_temp.jpg"
        test = root / f"{stem}_test.jpg"
        label = root / label_rel
        if temp.exists() and test.exists() and label.exists():
            pairs.append((Path(stem).name, temp, test, label))
    return pairs


def load_gt(label_path):
    """정답 파일: 한 줄에 'x1 y1 x2 y2 type' (픽셀 좌표, type 1~6)"""
    boxes = []
    for line in label_path.read_text().splitlines():
        vals = line.replace(",", " ").split()
        if len(vals) != 5:
            continue
        x1, y1, x2, y2, c = map(int, vals)
        boxes.append({"box": (x1, y1, x2, y2), "cls": c})
    return boxes


# ---------------------------------------------------------------- 채점
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def grade(user, gt, iou_thr):
    """
    위치(IoU)가 가장 잘 맞는 쌍부터 1:1로 짝을 짓고 결과를 분류한다.
      correct      위치 O, 종류 O  -> 정답
      wrong_class  위치 O, 종류 X  -> 오답 (학습용으로 따로 표시)
      false        짝이 없는 내 박스  -> 오탐
      missed       짝이 없는 정답 박스 -> 놓침
    """
    cands = sorted(
        ((iou(u["box"], g["box"]), i, j) for i, u in enumerate(user) for j, g in enumerate(gt)),
        reverse=True,
    )
    user_match, gt_match = {}, {}
    for v, i, j in cands:
        if v <= iou_thr:
            break
        if i in user_match or j in gt_match:
            continue
        user_match[i] = (j, v)
        gt_match[j] = (i, v)

    correct = sum(1 for i, (j, _) in user_match.items() if user[i]["cls"] == gt[j]["cls"])
    p = correct / len(user) if user else (1.0 if not gt else 0.0)
    r = correct / len(gt) if gt else 1.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {
        "user_match": user_match, "gt_match": gt_match,
        "correct": correct,
        "wrong_class": len(user_match) - correct,
        "false": len(user) - len(user_match),
        "missed": len(gt) - len(gt_match),
        "precision": p, "recall": r, "score": round(f * 100, 1),
    }


def build_result(user, gt, r):
    """화면으로 보낼 채점 결과 (박스별 판정 포함)"""
    user_out = []
    for i, u in enumerate(user):
        if i in r["user_match"]:
            j, v = r["user_match"][i]
            status = "correct" if u["cls"] == gt[j]["cls"] else "wrong_class"
            user_out.append({"status": status, "gt_index": j, "iou": round(v, 3)})
        else:
            best = max((iou(u["box"], g["box"]) for g in gt), default=0.0)
            user_out.append({"status": "false", "gt_index": None, "iou": round(best, 3)})
    gt_out = [
        {"box": list(g["box"]), "cls": g["cls"],
         "matched_user": r["gt_match"][j][0] if j in r["gt_match"] else None}
        for j, g in enumerate(gt)
    ]
    keys = ("correct", "wrong_class", "false", "missed", "score")
    return {**{k: r[k] for k in keys},
            "precision": round(r["precision"], 3), "recall": round(r["recall"], 3),
            "user": user_out, "gt": gt_out}


# ---------------------------------------------------------------- 서버
class QuizData:
    def __init__(self, root, seed, iou_thr):
        self.iou_thr = iou_thr
        self.splits = {}
        rng = random.Random(seed)
        for split in SPLITS:
            pairs = load_pairs(root, split)
            rng.shuffle(pairs)
            self.splits[split] = pairs
        self.log_lock = threading.Lock()

    def get(self, split, pos):
        pairs = self.splits[split]
        pos = int(pos) % len(pairs)
        return pos, pairs[pos]

    def write_log(self, row):
        with self.log_lock:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            new_file = not LOG_PATH.exists()
            with open(LOG_PATH, "a", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if new_file:
                    writer.writeheader()
                writer.writerow(row)


def make_handler(data):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # 요청마다 터미널에 찍히는 로그 끄기

        def send_bytes(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_bytes(body, "application/json; charset=utf-8", code)

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in ("/", "/index.html"):
                    self.send_bytes((UI_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/meta":
                    self.send_json({
                        "classes": CLASSES,
                        "splits": {s: len(p) for s, p in data.splits.items()},
                        "iou": data.iou_thr,
                    })
                elif url.path == "/api/item":
                    split = q["split"]
                    pos, (img_id, *_rest) = data.get(split, q["p"])
                    self.send_json({"split": split, "p": pos, "total": len(data.splits[split]), "id": img_id})
                elif url.path == "/api/image":
                    _, (_id, temp, test, _label) = data.get(q["split"], q["p"])
                    kind = q.get("kind", "test")
                    if kind == "diff":
                        diff = cv2.absdiff(imread_gray(temp), imread_gray(test))
                        ok, buf = cv2.imencode(".png", diff)
                        self.send_bytes(buf.tobytes(), "image/png")
                    else:
                        path = temp if kind == "temp" else test
                        self.send_bytes(path.read_bytes(), "image/jpeg")
                else:
                    self.send_json({"error": "not found"}, 404)
            except (KeyError, ValueError) as e:
                self.send_json({"error": f"잘못된 요청: {e}"}, 400)

        def do_POST(self):
            if urlparse(self.path).path != "/api/grade":
                self.send_json({"error": "not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                split = body["split"]
                _, (img_id, _t, _s, label) = data.get(split, body["p"])
                user = [
                    {"box": tuple(int(round(v)) for v in b["box"]), "cls": int(b["cls"])}
                    for b in body.get("boxes", [])
                ]
            except (KeyError, ValueError, TypeError) as e:
                self.send_json({"error": f"잘못된 요청: {e}"}, 400)
                return

            gt = load_gt(label)
            r = grade(user, gt, data.iou_thr)
            data.write_log({
                "time": time.strftime("%Y-%m-%d %H:%M:%S"), "split": split, "image_id": img_id,
                "n_gt": len(gt), "n_user": len(user), "correct": r["correct"],
                "wrong_class": r["wrong_class"], "false": r["false"], "missed": r["missed"],
                "score": r["score"],
            })
            self.send_json(build_result(user, gt, r))

    return Handler


def start_server(args):
    """문제를 불러오고 로컬 서버를 만든다. (server, url) 반환"""
    data = QuizData(args.data, args.seed, args.iou)
    handler = make_handler(data)
    for port in range(args.port, args.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit("사용할 수 있는 포트를 찾지 못했습니다. --port 로 다른 번호를 지정해 주세요.")

    counts = ", ".join(f"{s} {len(p)}문제" for s, p in data.splits.items())
    print(f"문제를 불러왔습니다 ({counts}).")
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


# ---------------------------------------------------------------- 창
class QuizWindow(QMainWindow):
    def __init__(self, url):
        super().__init__()
        self.setWindowTitle("PCB 불량 찾기 연습")
        self.resize(1600, 960)
        self.setMinimumSize(1100, 700)

        self.view = QWebEngineView(self)
        # 페이지가 뜨기 전 흰 화면이 번쩍이지 않도록 배경을 어둡게
        self.view.page().setBackgroundColor(QColor("#0c0e13"))
        # 우클릭 드래그를 화면 이동에 쓰므로 기본 우클릭 메뉴 끄기
        self.view.setContextMenuPolicy(Qt.NoContextMenu)
        self.view.setUrl(QUrl(url))
        self.setCentralWidget(self.view)
        self.view.setFocus()


def main():
    parser = argparse.ArgumentParser(description="DeepPCB 불량 찾기 연습 도구")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="PCBData 폴더 경로")
    parser.add_argument("--iou", type=float, default=0.33, help="위치 정답 기준 IoU (공식 기준 0.33)")
    parser.add_argument("--seed", type=int, default=None, help="문제 순서 고정용 숫자 (없으면 매번 랜덤)")
    parser.add_argument("--port", type=int, default=8765, help="내부 서버 포트")
    args = parser.parse_args()

    # 이미지 제공과 채점을 맡는 내부 서버를 백그라운드에서 실행
    server, url = start_server(args)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    app = QApplication(sys.argv)
    window = QuizWindow(url)
    window.show()
    code = app.exec()

    server.shutdown()
    server.server_close()
    print(f"종료합니다. 채점 기록: {LOG_PATH}")
    sys.exit(code)


if __name__ == "__main__":
    main()
