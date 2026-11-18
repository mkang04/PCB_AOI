"""검출기 비교 결과(comparison.json)와 YOLO 학습 기록(results.csv)으로 문서용 그래프를 만든다.

사용법:
    python tools/6-5_plot_comparison.py --comparison outputs/detector_comparison/comparison_날짜시간 \
        --yolo-run outputs/yolo/yolo_날짜시간 --output docs/images/6-3
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 범주형 색: 모델마다 고정(검증된 팔레트 1~3번 슬롯)
METHODS = [("rf", "RF (AKAZE)", "#2a78d6"), ("rfdetr", "RF-DETR", "#eb6834"), ("yolo", "YOLO11s", "#1baf7a")]
MARKERS = {"rf": "o", "rfdetr": "s", "yolo": "D"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": .8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False,
})


def save(fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("저장", path)


def dot_rows(ax, rows, values, xlabel, xlim):
    """행(지표·결함)마다 세 모델 값을 점으로 찍는다(0에서 시작하지 않는 축이라 막대 대신 점)."""
    offsets = {"rf": -.2, "rfdetr": 0, "yolo": .2}
    for key, name, color in METHODS:
        ys = [i + offsets[key] for i in range(len(rows))]
        xs = [values[key][r] for r in rows]
        ax.scatter(xs, ys, s=46, color=color, marker=MARKERS[key], label=name, zorder=3,
                   edgecolor="white", linewidth=1.5)
        for x, y in zip(xs, ys):
            ax.text(x + (xlim[1] - xlim[0]) * .012, y, f"{x:.3f}", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3)


def plot_comparison(comparison, out):
    data = json.loads((comparison / "comparison.json").read_text(encoding="utf-8-sig"))
    m = data["methods"]
    test = {k: m[k]["test_all"] for k, _, _ in METHODS}
    # 평균 처리 시간은 summary.csv의 test 전체 행에서 읽는다
    with (comparison / "summary.csv").open(encoding="utf-8-sig") as handle:
        timing = {r["method"]: float(r["mean_ms"]) for r in csv.DictReader(handle)
                  if r["scope"] == "test_all" and r["iou"] == "0.3"}

    # 1) 전체 지표
    rows = ["F1", "Precision", "Recall"]
    keys = {"F1": "f1", "Precision": "precision", "Recall": "recall"}
    values = {k: {r: test[k]["0.3"]["classification"][keys[r]] for r in rows} for k, _, _ in METHODS}
    fig, ax = plt.subplots(figsize=(7, 3))
    dot_rows(ax, rows, values, "값 (test 499장, IoU 0.3, 클래스 일치)", (.89, .96))
    save(fig, out / "fig1_overall.png")

    # 2) 놓친 결함(FN)·잘못 잡은 것(FP): 같은 눈금의 막대 두 칸
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, (field, title) in zip(axes, [("fn", "놓친 결함 (FN)"), ("fp", "잘못 잡은 것 (FP)")]):
        names = [n for _, n, _ in METHODS]
        counts = [test[k]["0.3"]["classification"][field] for k, _, _ in METHODS]
        bars = ax.bar(names, counts, color=[c for _, _, c in METHODS], width=.6, edgecolor="white", linewidth=2)
        ax.bar_label(bars, padding=3, fontsize=9, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("박스 수 (test 499장)")
    save(fig, out / "fig2_errors.png")

    # 3) IoU 기준에 따른 F1 변화
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for key, name, color in METHODS:
        ys = [test[key]["0.3"]["classification"]["f1"], test[key]["0.5"]["classification"]["f1"]]
        ax.plot([0, 1], ys, color=color, linewidth=2, marker=MARKERS[key], markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
        ax.text(1.04, ys[1], f"{name} {ys[1]:.3f}", va="center", fontsize=9, color=INK)
        ax.text(-.04, ys[0], f"{ys[0]:.3f}", va="center", ha="right", fontsize=9, color=MUTED)
    ax.set_xticks([0, 1], ["IoU 0.3", "IoU 0.5 (박스 위치를 더 엄격히)"])
    ax.set_xlim(-.3, 1.6)
    ax.set_ylim(.8, .95)
    ax.set_ylabel("F1 (test 499장)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3)
    save(fig, out / "fig3_iou.png")

    # 4) 결함 종류별 F1
    classes = data["class_names"]
    values = {k: {c["class_name"]: c["f1"] for c in test[k]["0.3"]["per_class"]} for k, _, _ in METHODS}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    dot_rows(ax, classes, values, "결함 종류별 F1 (test 499장, IoU 0.3)", (.82, .99))
    save(fig, out / "fig4_per_class.png")

    # 5) 처리 시간: 0에서 시작하는 가로 막대
    fig, ax = plt.subplots(figsize=(7, 2.6))
    hw = {"rf": "Intel CPU", "rfdetr": "Tesla T4 GPU", "yolo": "Tesla T4 GPU"}
    labels = [f"{n}\n({hw[k]})" for k, n, _ in METHODS]
    times = [timing[k] for k, _, _ in METHODS]
    bars = ax.barh(labels, times, color=[c for _, _, c in METHODS], height=.55, edgecolor="white", linewidth=2)
    ax.bar_label(bars, labels=[f"{t:.1f} ms" for t in times], padding=4, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("이미지 1장 평균 처리 시간 (ms, 짧을수록 빠름)")
    ax.set_xlim(0, max(times) * 1.18)
    ax.grid(axis="y", visible=False)
    save(fig, out / "fig5_time.png")

    # 6) val에서 confidence 기준 고르기
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for key, name, color in METHODS:
        trials = m[key]["threshold_trials"]
        if not trials:
            continue
        ax.plot([t["threshold"] for t in trials], [t["f1"] for t in trials], color=color, linewidth=2,
                marker=MARKERS[key], markersize=4, label=name)
        best = m[key]["threshold"]
        f1 = next(t["f1"] for t in trials if abs(t["threshold"] - best) < 1e-9)
        ax.scatter([best], [f1], s=90, color=color, marker=MARKERS[key], edgecolor="white", linewidth=2, zorder=4)
        ax.annotate(f"선택 {best:.2f}\nF1 {f1:.3f}", (best, f1), textcoords="offset points",
                    xytext=(0, -34), ha="center", fontsize=8, color=INK)
    ax.set_xlabel("confidence 기준값")
    ax.set_ylabel("F1 (val 150장)")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower left")
    save(fig, out / "fig6_threshold.png")


def plot_yolo(run, out):
    with (run / "train/results.csv").open(encoding="utf-8-sig") as handle:
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(handle)]
    epochs = [int(r["epoch"]) for r in rows]
    best = max(rows, key=lambda r: r["metrics/mAP50-95(B)"])
    best_epoch = int(best["epoch"])

    # 7) 학습 곡선: 성능과 loss는 눈금이 달라 두 칸으로 나눈다(이중 축 금지)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    series = [("metrics/mAP50(B)", "val mAP50", "#2a78d6"), ("metrics/mAP50-95(B)", "val mAP50-95", "#eb6834")]
    for key, name, color in series:
        top.plot(epochs, [r[key] for r in rows], color=color, linewidth=2, label=name)
    top.set_ylabel("val 성능 (높을수록 좋음)")
    top.set_ylim(0, 1)
    losses = [("train/box_loss", "train box loss", "#2a78d6"), ("val/box_loss", "val box loss", "#eb6834")]
    for key, name, color in losses:
        bottom.plot(epochs, [r[key] for r in rows], color=color, linewidth=2, label=name)
    bottom.set_ylabel("box loss (낮을수록 좋음)")
    bottom.set_xlabel("epoch")
    bottom.set_ylim(0, None)
    for ax in (top, bottom):
        ax.axvline(best_epoch, color=MUTED, linewidth=1, linestyle="--")
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    top.annotate(f"best epoch {best_epoch}\nmAP50-95 {best['metrics/mAP50-95(B)']:.3f}",
                 (best_epoch, best["metrics/mAP50-95(B)"]), textcoords="offset points", xytext=(-10, 6),
                 ha="right", va="bottom", fontsize=8, color=INK)
    bottom.text(epochs[-1], .15, f"조기 종료 (epoch {epochs[-1]})", ha="right", fontsize=8, color=MUTED)
    save(fig, out / "fig7_yolo_training.png")

    # Ultralytics가 만든 원본 그림도 함께 복사
    for name in ("results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png"):
        source = run / "train" / name
        if source.is_file():
            shutil.copyfile(source, out / f"yolo_{name}")
            print("복사", out / f"yolo_{name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--yolo-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/images/6-3"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_comparison(args.comparison, args.output)
    plot_yolo(args.yolo_run, args.output)


if __name__ == "__main__":
    main()
