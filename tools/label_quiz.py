"""
DeepPCB 불량 찾기 연습 도구 (Label Quiz)

템플릿(정상) 이미지와 테스트 이미지를 나란히 보고, 테스트 이미지에서 불량을 찾아
직접 박스를 그린 뒤 정답과 비교해 채점받는 도구입니다.

채점 기준은 DeepPCB 공식 평가와 같습니다.
  - 내 박스와 정답 박스의 IoU(겹치는 정도)가 0.33보다 크고 종류까지 같으면 정답
  - 점수 = F-score x 100  (P = 맞힌 수 / 내가 그린 수, R = 맞힌 수 / 정답 수)

실행 (Anaconda Prompt, 프로젝트 폴더에서):
  conda activate pcb_aoi
  python tools/label_quiz.py
  python tools/label_quiz.py --split test --seed 7    # 다른 문제 세트

조작 방법:
  마우스 드래그  테스트 이미지(오른쪽)에 박스 그리기
  1 ~ 6         그릴 불량 종류 선택
  Z             마지막 박스 지우기      X  전체 지우기
  Enter         채점 (정답 공개)        N  다음 문제
  D             왼쪽을 '차이 영상' 힌트로 바꾸기 (다시 누르면 원래대로)
  툴바 돋보기    확대 (확대 중에는 박스가 안 그려짐, 돋보기를 다시 눌러 해제)
  Q / 창 닫기    종료 (결과 요약 출력 + outputs/label_quiz_log.csv 저장)
"""

import argparse
import csv
import random
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "dataset" / "DeepPCB" / "PCBData"
LOG_PATH = PROJECT_ROOT / "outputs" / "label_quiz_log.csv"

CLASS_NAMES = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "copper", 6: "pin-hole"}
CLASS_DESC = {
    1: "단선 - 이어져야 할 선이 끊어짐",
    2: "합선 - 떨어져야 할 선끼리 붙음",
    3: "마우스바이트 - 선 가장자리가 파임",
    4: "스퍼 - 선에서 가시처럼 튀어나옴",
    5: "잔동 - 없어야 할 곳에 구리가 남음",
    6: "핀홀 - 구리 면에 작은 구멍",
}
CLASS_COLORS = {1: "#e6194b", 2: "#3cb44b", 3: "#4363d8", 4: "#f58231", 5: "#911eb4", 6: "#00a3a3"}

COLOR_CORRECT = "#00c853"
COLOR_WRONG_CLASS = "#ff9100"
COLOR_FALSE = "#d50000"
COLOR_GT = "#00b8d4"


# ---------------------------------------------------------------- data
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
        stem = img_rel[: -len(".jpg")]  # group00041/00041/00041000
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


# ---------------------------------------------------------------- scoring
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
    wrong_class = len(user_match) - correct
    false = len(user) - len(user_match)
    missed = len(gt) - len(gt_match)

    p = correct / len(user) if user else (1.0 if not gt else 0.0)
    r = correct / len(gt) if gt else 1.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {
        "user_match": user_match, "gt_match": gt_match,
        "correct": correct, "wrong_class": wrong_class, "false": false, "missed": missed,
        "precision": p, "recall": r, "score": round(f * 100, 1),
    }


# ---------------------------------------------------------------- app
def setup_matplotlib():
    for name in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    # 이 도구에서 쓰는 키와 겹치는 matplotlib 기본 단축키 끄기
    plt.rcParams["keymap.back"] = ["left"]
    plt.rcParams["keymap.forward"] = ["right"]
    plt.rcParams["keymap.save"] = ["ctrl+s"]
    for k in ["keymap.grid", "keymap.grid_minor", "keymap.xscale", "keymap.yscale"]:
        plt.rcParams[k] = []


class LabelQuiz:
    def __init__(self, pairs, split, iou_thr, seed):
        self.pairs = pairs
        self.split = split
        self.iou_thr = iou_thr
        self.order = list(range(len(pairs)))
        random.Random(seed).shuffle(self.order)
        self.pos = -1

        self.cur_cls = 1
        self.user, self.gt, self.result = [], [], None
        self.show_diff = False
        self.box_artists = []
        self.history = []
        # 위치가 맞은 박스에 대해 [정답 종류][내가 고른 종류] 횟수
        self.confusion = np.zeros((7, 7), dtype=int)
        self.missed_by_cls = np.zeros(7, dtype=int)
        self.gt_by_cls = np.zeros(7, dtype=int)

        self.fig = plt.figure(figsize=(15, 9))
        self.fig.canvas.manager.set_window_title("DeepPCB 불량 찾기 연습")
        gs = self.fig.add_gridspec(2, 2, height_ratios=[5, 1.5], hspace=0.08, wspace=0.04,
                                   left=0.02, right=0.98, top=0.95, bottom=0.02)
        self.ax_ref = self.fig.add_subplot(gs[0, 0])
        self.ax_test = self.fig.add_subplot(gs[0, 1], sharex=self.ax_ref, sharey=self.ax_ref)
        self.ax_info = self.fig.add_subplot(gs[1, :])
        self.ax_info.axis("off")
        for ax in (self.ax_ref, self.ax_test):
            ax.set_xticks([])
            ax.set_yticks([])

        blank = np.zeros((640, 640), dtype=np.uint8)
        self.im_ref = self.ax_ref.imshow(blank, cmap="gray", vmin=0, vmax=255)
        self.im_test = self.ax_test.imshow(blank, cmap="gray", vmin=0, vmax=255)
        self.info_text = self.ax_info.text(0, 1, "", va="top", ha="left", fontsize=10.5,
                                           transform=self.ax_info.transAxes)

        self.selector = RectangleSelector(
            self.ax_test, self.on_select, useblit=True, button=[1],
            minspanx=3, minspany=3, spancoords="data", interactive=False,
            props=dict(edgecolor="yellow", fill=False, linewidth=1.5),
        )
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)

        self.next_image()

    # ---------- 문제 넘기기
    def next_image(self):
        self.pos = (self.pos + 1) % len(self.order)
        img_id, temp_p, test_p, label_p = self.pairs[self.order[self.pos]]
        self.img_id = img_id
        self.temp = imread_gray(temp_p)
        self.test = imread_gray(test_p)
        self.gt = load_gt(label_p)
        self.user, self.result = [], None
        self.show_diff = False

        h, w = self.test.shape
        self.im_test.set_data(self.test)
        self.im_test.set_extent((-0.5, w - 0.5, h - 0.5, -0.5))
        self.update_left()
        self.ax_ref.set_xlim(-0.5, w - 0.5)
        self.ax_ref.set_ylim(h - 0.5, -0.5)
        self.ax_test.set_title(f"테스트 (검사 대상)  -  여기에 박스를 그리세요   [{img_id}]", fontsize=11)
        self.redraw()

    def update_left(self):
        if self.show_diff:
            diff = cv2.absdiff(self.temp, self.test)
            self.im_ref.set_data(diff)
            self.ax_ref.set_title("힌트: 차이 영상 |템플릿 - 테스트|  (D로 되돌리기)", fontsize=11)
        else:
            self.im_ref.set_data(self.temp)
            self.ax_ref.set_title("템플릿 (정상 기판)", fontsize=11)
        h, w = self.temp.shape
        self.im_ref.set_extent((-0.5, w - 0.5, h - 0.5, -0.5))

    # ---------- 입력 처리
    def on_select(self, eclick, erelease):
        if self.result is not None or eclick.xdata is None or erelease.xdata is None:
            return
        h, w = self.test.shape
        x1, x2 = sorted([eclick.xdata, erelease.xdata])
        y1, y2 = sorted([eclick.ydata, erelease.ydata])
        box = (int(max(0, round(x1))), int(max(0, round(y1))),
               int(min(w, round(x2))), int(min(h, round(y2))))
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            return
        self.user.append({"box": box, "cls": self.cur_cls})
        self.redraw()

    def on_key(self, event):
        key = (event.key or "").lower()
        if key in [str(c) for c in CLASS_NAMES]:
            self.cur_cls = int(key)
            self.redraw()
        elif key == "z" and self.result is None and self.user:
            self.user.pop()
            self.redraw()
        elif key == "x" and self.result is None:
            self.user = []
            self.redraw()
        elif key == "enter" and self.result is None:
            self.submit()
        elif key == "n":
            self.next_image()
        elif key == "d":
            self.show_diff = not self.show_diff
            self.update_left()
            self.fig.canvas.draw_idle()

    def submit(self):
        r = grade(self.user, self.gt, self.iou_thr)
        self.result = r
        for j, g in enumerate(self.gt):
            self.gt_by_cls[g["cls"]] += 1
            if j in r["gt_match"]:
                i, _ = r["gt_match"][j]
                self.confusion[g["cls"], self.user[i]["cls"]] += 1
            else:
                self.missed_by_cls[g["cls"]] += 1
        self.history.append({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "split": self.split, "image_id": self.img_id,
            "n_gt": len(self.gt), "n_user": len(self.user), "correct": r["correct"],
            "wrong_class": r["wrong_class"], "false": r["false"], "missed": r["missed"], "score": r["score"],
        })
        self.redraw()

    # ---------- 그리기
    def add_box(self, box, color, label, style="-", lw=1.6, below=False):
        x1, y1, x2, y2 = box
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=lw, linestyle=style)
        self.ax_test.add_patch(rect)
        ty, va = (y2 + 2, "top") if below else (y1 - 2, "bottom")
        txt = self.ax_test.text(x1, ty, label, color="white", fontsize=8, va=va, ha="left",
                                bbox=dict(facecolor=color, edgecolor="none", pad=1, alpha=0.85))
        self.box_artists += [rect, txt]

    def redraw(self):
        for a in self.box_artists:
            a.remove()
        self.box_artists = []

        if self.result is None:
            for u in self.user:
                self.add_box(u["box"], CLASS_COLORS[u["cls"]], CLASS_NAMES[u["cls"]])
        else:
            r = self.result
            for j, g in enumerate(self.gt):
                name = CLASS_NAMES[g["cls"]]
                if j in r["gt_match"]:
                    self.add_box(g["box"], COLOR_GT, f"정답 {name}", style="--", lw=1.2, below=True)
                else:
                    self.add_box(g["box"], COLOR_FALSE, f"놓침 {name}", style="--", lw=2.2, below=True)
            for i, u in enumerate(self.user):
                mine = CLASS_NAMES[u["cls"]]
                if i in r["user_match"]:
                    j, v = r["user_match"][i]
                    if u["cls"] == self.gt[j]["cls"]:
                        self.add_box(u["box"], COLOR_CORRECT, f"O {mine} (IoU {v:.2f})")
                    else:
                        self.add_box(u["box"], COLOR_WRONG_CLASS,
                                     f"종류X {mine} -> {CLASS_NAMES[self.gt[j]['cls']]}")
                else:
                    self.add_box(u["box"], COLOR_FALSE, f"오탐 {mine}")

        self.info_text.set_text(self.info())
        self.fig.canvas.draw_idle()

    def info(self):
        cls_line = "   ".join(
            (f"[{c}:{n}]" if c == self.cur_cls else f" {c}:{n} ") for c, n in CLASS_NAMES.items()
        )
        lines = [
            f"현재 종류 → {self.cur_cls}:{CLASS_NAMES[self.cur_cls]}  ({CLASS_DESC[self.cur_cls]})",
            f"종류 선택(숫자키):  {cls_line}",
            "드래그: 박스 | Z: 되돌리기 | X: 전체 지우기 | Enter: 채점 | N: 다음 | D: 차이 영상 힌트 | 툴바 돋보기: 확대 | Q: 종료",
            "",
        ]
        if self.result is None:
            lines.append(f"문제 {len(self.history) + 1}  -  그린 박스 {len(self.user)}개.  "
                         f"다 찾았다고 생각하면 Enter를 누르세요.")
        else:
            r = self.result
            lines.append(
                f"이번 점수 {r['score']}점   |   정답 {r['correct']}  /  종류 틀림 {r['wrong_class']}  /  "
                f"오탐 {r['false']}  /  놓침 {r['missed']}   (정답 박스 {len(self.gt)}개)   →  N: 다음 문제"
            )
        if self.history:
            avg = sum(h["score"] for h in self.history) / len(self.history)
            n_gt = sum(h["n_gt"] for h in self.history)
            found = sum(h["correct"] for h in self.history)
            lines.append(f"누적: {len(self.history)}문제, 평균 {avg:.1f}점, 정답 박스 {n_gt}개 중 {found}개 맞힘")
        return "\n".join(lines)

    # ---------- 종료
    def on_close(self, _event):
        if not self.history:
            print("채점한 문제가 없어서 저장하지 않았습니다.")
            return
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        new_file = not LOG_PATH.exists()
        with open(LOG_PATH, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.history[0].keys()))
            if new_file:
                writer.writeheader()
            writer.writerows(self.history)

        avg = sum(h["score"] for h in self.history) / len(self.history)
        print("\n================ 연습 결과 ================")
        print(f"푼 문제 {len(self.history)}개, 평균 점수 {avg:.1f}점")
        print("\n[불량 종류별]  정답 개수 / 맞힘 / 종류 틀림 / 놓침")
        for c, name in CLASS_NAMES.items():
            total = self.gt_by_cls[c]
            if total == 0:
                continue
            ok = self.confusion[c, c]
            wrong = self.confusion[c].sum() - ok
            print(f"  {name:<10} {total:>4} / {ok:>4} / {wrong:>4} / {self.missed_by_cls[c]:>4}"
                  f"   (맞힌 비율 {ok / total * 100:5.1f}%)")

        print("\n[헷갈린 종류]  위치는 맞혔는데 종류를 잘못 고른 경우")
        mixed = [(self.confusion[g, u], g, u) for g in CLASS_NAMES for u in CLASS_NAMES
                 if g != u and self.confusion[g, u] > 0]
        if mixed:
            for n, g, u in sorted(mixed, reverse=True):
                print(f"  정답 {CLASS_NAMES[g]:<10} → 내가 고른 것 {CLASS_NAMES[u]:<10} {n}번")
        else:
            print("  없음")
        print(f"\n기록 저장: {LOG_PATH}")


def main():
    parser = argparse.ArgumentParser(description="DeepPCB 불량 찾기 연습 도구")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="PCBData 폴더 경로")
    parser.add_argument("--split", choices=["trainval", "test"], default="trainval", help="문제 세트")
    parser.add_argument("--iou", type=float, default=0.33, help="위치 정답 기준 IoU (공식 기준 0.33)")
    parser.add_argument("--seed", type=int, default=None, help="문제 순서 고정용 숫자 (없으면 매번 랜덤)")
    args = parser.parse_args()

    pairs = load_pairs(args.data, args.split)
    if not pairs:
        raise SystemExit(f"문제를 찾지 못했습니다: {args.data}")
    print(f"{args.split} 세트에서 {len(pairs)}문제를 불러왔습니다. 창을 닫으면 결과가 나옵니다.")

    setup_matplotlib()
    LabelQuiz(pairs, args.split, args.iou, args.seed)
    plt.show()


if __name__ == "__main__":
    main()
