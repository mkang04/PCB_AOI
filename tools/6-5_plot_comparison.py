"""검출기 비교 결과(comparison.json)와 YOLO 학습 기록(results.csv)으로 문서용 그래프를 만든다.

사용법:
    python tools/6-5_plot_comparison.py --comparison outputs/detector_comparison/comparison_날짜시간 \
        --yolo-run outputs/yolo/yolo_날짜시간 [outputs/yolov8s/yolo_날짜시간 ...] --output docs/images/6-3

비교 결과에 들어 있는 방법(2개 이상)을 모두 그린다. --yolo-run은 생략하거나 여러 개 줄 수 있다.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 방법마다 고정한 이름·색·모양(색은 순위가 아니라 방법을 따른다).
# 검증: RF·RF-DETR·YOLO11s 조합, YOLOv8s·YOLO11s·YOLO26s 조합 각각 색각 이상 검사 통과.
# 다섯 개를 한 그림에 넣으면 YOLOv8s(보라)와 RF(파랑)가 비슷해지므로 모양(marker)으로도 구분한다.
STYLES = {
    "rf": ("RF (AKAZE)", "#2a78d6", "o"),
    "rfdetr": ("RF-DETR", "#eb6834", "s"),
    "yolo": ("YOLO11s", "#1baf7a", "D"),  # 버전 구분 전 비교 결과(method "yolo")는 YOLO11s
    "yolo11s": ("YOLO11s", "#1baf7a", "D"),
    "yolov8s": ("YOLOv8s", "#6250d6", "^"),
    "yolo26s": ("YOLO26s", "#eda100", "v"),
}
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
    """행(지표·결함)마다 모델 값을 점으로 찍는다(0에서 시작하지 않는 축이라 막대 대신 점)."""
    every = [v for k in values for v in values[k].values()]
    xlim = xlim or (round(min(every) - .015, 2), round(max(every) + .02, 2))
    step = .6 / max(len(values) - 1, 1)
    for index, (key, name, color, marker) in enumerate(methods_of(values)):
        ys = [i - .3 + index * step for i in range(len(rows))]
        xs = [values[key][r] for r in rows]
        ax.scatter(xs, ys, s=46, color=color, marker=marker, label=name, zorder=3,
                   edgecolor="white", linewidth=1.5)
        for x, y in zip(xs, ys):
            ax.text(x + (xlim[1] - xlim[0]) * .012, y, f"{x:.3f}", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=len(values))


def methods_of(keys):
    """비교 결과의 방법 순서대로 (키, 이름, 색, 모양)을 돌려준다."""
    unknown = [k for k in keys if k not in STYLES]
    if unknown:
        raise ValueError(f"그래프 스타일이 정해지지 않은 방법입니다 {unknown}. STYLES에 추가하세요")
    return [(k, *STYLES[k]) for k in keys]


def spread(values, gap):
    """글자 y 위치가 gap보다 가까우면 위에서부터 아래로 밀어 겹치지 않게 한다."""
    placed, last = {}, None
    for key, value in sorted(values.items(), key=lambda item: -item[1]):
        y = value if last is None else min(value, last - gap)
        placed[key] = last = y
    return placed


def hardware_label(provenance):
    hw = provenance.get("hardware") or provenance.get("training", {}).get("hardware") or {}
    if hw.get("gpu"):
        return f"{hw['gpu']} GPU"
    return "Intel CPU" if "Intel" in (hw.get("cpu") or "") else "CPU"


def plot_comparison(comparison, out):
    data = json.loads((comparison / "comparison.json").read_text(encoding="utf-8-sig"))
    m = data["methods"]
    METHODS = methods_of(list(m))
    test = {k: m[k]["test_all"] for k, *_ in METHODS}
    # 평균 처리 시간은 summary.csv의 test 전체 행에서 읽는다
    with (comparison / "summary.csv").open(encoding="utf-8-sig") as handle:
        timing = {r["method"]: float(r["mean_ms"]) for r in csv.DictReader(handle)
                  if r["scope"] == "test_all" and r["iou"] == "0.3"}

    # 1) 전체 지표
    rows = ["F1", "Precision", "Recall"]
    keys = {"F1": "f1", "Precision": "precision", "Recall": "recall"}
    values = {k: {r: test[k]["0.3"]["classification"][keys[r]] for r in rows} for k, *_ in METHODS}
    fig, ax = plt.subplots(figsize=(7, 3))
    dot_rows(ax, rows, values, "값 (test 499장, IoU 0.3, 클래스 일치)", None)
    save(fig, out / "fig1_overall.png")

    # 2) 놓친 결함(FN)·잘못 잡은 것(FP): 같은 눈금의 막대 두 칸
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, (field, title) in zip(axes, [("fn", "놓친 결함 (FN)"), ("fp", "잘못 잡은 것 (FP)")]):
        names = [n for _, n, _, _ in METHODS]
        counts = [test[k]["0.3"]["classification"][field] for k, *_ in METHODS]
        bars = ax.bar(names, counts, color=[c for _, _, c, _ in METHODS], width=.6, edgecolor="white", linewidth=2)
        ax.bar_label(bars, padding=3, fontsize=9, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("박스 수 (test 499장)")
    save(fig, out / "fig2_errors.png")

    # 3) IoU 기준에 따른 F1 변화
    fig, ax = plt.subplots(figsize=(6, 3.4))
    pairs = {key: [test[key]["0.3"]["classification"]["f1"], test[key]["0.5"]["classification"]["f1"]]
             for key, *_ in METHODS}
    lows = [v for ys in pairs.values() for v in ys]
    bottom, top = round(min(lows) - .02, 2), round(max(lows) + .015, 2)
    # 값이 붙어 있으면 글자가 겹치므로 글자 위치만 최소 간격으로 벌린다(점 위치는 그대로)
    left = spread({k: ys[0] for k, ys in pairs.items()}, (top - bottom) * .06)
    right = spread({k: ys[1] for k, ys in pairs.items()}, (top - bottom) * .06)
    for key, name, color, marker in METHODS:
        ys = pairs[key]
        ax.plot([0, 1], ys, color=color, linewidth=2, marker=marker, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
        ax.text(1.04, right[key], f"{name} {ys[1]:.3f}", va="center", fontsize=9, color=INK)
        ax.text(-.04, left[key], f"{ys[0]:.3f}", va="center", ha="right", fontsize=9, color=MUTED)
    ax.set_xticks([0, 1], ["IoU 0.3", "IoU 0.5 (박스 위치를 더 엄격히)"])
    ax.set_xlim(-.3, 1.6)
    ax.set_ylim(bottom, top)
    ax.set_ylabel("F1 (test 499장)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=len(METHODS))
    save(fig, out / "fig3_iou.png")

    # 4) 결함 종류별 F1
    classes = data["class_names"]
    values = {k: {c["class_name"]: c["f1"] for c in test[k]["0.3"]["per_class"]} for k, *_ in METHODS}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    dot_rows(ax, classes, values, "결함 종류별 F1 (test 499장, IoU 0.3)", None)
    save(fig, out / "fig4_per_class.png")

    # 5) 처리 시간: 0에서 시작하는 가로 막대
    fig, ax = plt.subplots(figsize=(7, .2 + .8 * len(METHODS)))
    labels = [f"{n}\n({hardware_label(m[k]['provenance'])})" for k, n, _, _ in METHODS]
    times = [timing[k] for k, *_ in METHODS]
    bars = ax.barh(labels, times, color=[c for _, _, c, _ in METHODS], height=.55, edgecolor="white", linewidth=2)
    ax.bar_label(bars, labels=[f"{t:.1f} ms" for t in times], padding=4, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("이미지 1장 평균 처리 시간 (ms, 짧을수록 빠름)")
    ax.set_xlim(0, max(times) * 1.18)
    ax.grid(axis="y", visible=False)
    save(fig, out / "fig5_time.png")

    # 6) val에서 confidence 기준 고르기
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for index, (key, name, color, marker) in enumerate(METHODS):
        trials = m[key]["threshold_trials"]
        if not trials:
            continue
        ax.plot([t["threshold"] for t in trials], [t["f1"] for t in trials], color=color, linewidth=2,
                marker=marker, markersize=4, label=name)
        best = m[key]["threshold"]
        f1 = next(t["f1"] for t in trials if abs(t["threshold"] - best) < 1e-9)
        ax.scatter([best], [f1], s=90, color=color, marker=marker, edgecolor="white", linewidth=2, zorder=4)
        # 선택값이 겹쳐도 글자가 겹치지 않게 방법마다 아래로 조금씩 내린다
        ax.annotate(f"{name} {best:.2f}\nF1 {f1:.3f}", (best, f1), textcoords="offset points",
                    xytext=(0, -34 - 26 * index), ha="center", fontsize=8, color=INK)
    ax.set_xlabel("confidence 기준값")
    ax.set_ylabel("F1 (val 150장)")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower left")
    save(fig, out / "fig6_threshold.png")


def plot_yolo(run, out):
    """YOLO 학습 폴더 하나의 학습 곡선. 파일 이름에 모델 이름(yolo11s 등)을 붙인다."""
    model = Path(json.loads((run / "summary.json").read_text(encoding="utf-8-sig"))["model"]).stem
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
    top.set_title(STYLES.get(model, (model,))[0], fontsize=11, color=INK, loc="left", pad=28)
    save(fig, out / f"fig7_{model}_training.png")

    # Ultralytics가 만든 원본 그림도 함께 복사
    for name in ("results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png"):
        source = run / "train" / name
        if source.is_file():
            shutil.copyfile(source, out / f"{model}_{name}")
            print("복사", out / f"{model}_{name}")


def plot_training_compare(runs, out):
    """여러 YOLO 학습의 val mAP50-95 곡선을 한 그림에 겹쳐 그린다(같은 눈금이라 한 축)."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for run in runs:
        model = Path(json.loads((run / "summary.json").read_text(encoding="utf-8-sig"))["model"]).stem
        name, color, marker = STYLES.get(model, (model, MUTED, "o"))
        with (run / "train/results.csv").open(encoding="utf-8-sig") as handle:
            rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(handle)]
        epochs = [int(r["epoch"]) for r in rows]
        scores = [r["metrics/mAP50-95(B)"] for r in rows]
        best = max(range(len(rows)), key=scores.__getitem__)
        ax.plot(epochs, scores, color=color, linewidth=2, label=name)
        ax.scatter([epochs[best]], [scores[best]], s=80, color=color, marker=marker, edgecolor="white",
                   linewidth=2, zorder=4)
        ax.annotate(f"{name} best {epochs[best]}", (epochs[best], scores[best]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=INK)
        ax.text(epochs[-1] + .4, scores[-1], "종료", va="center", fontsize=8, color=MUTED)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val mAP50-95 (높을수록 좋음)")
    ax.set_ylim(0, .9)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=len(runs))
    save(fig, out / "fig8_training_compare.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--yolo-run", type=Path, nargs="*", default=[], help="YOLO 학습 폴더(여러 개 가능)")
    parser.add_argument("--output", type=Path, default=Path("docs/images/6-3"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_comparison(args.comparison, args.output)
    for run in args.yolo_run:
        plot_yolo(run, args.output)
    if len(args.yolo_run) > 1:
        plot_training_compare(args.yolo_run, args.output)


if __name__ == "__main__":
    main()
