"""RF-DETR Small 학습 및 공통 val/test 검출 결과 저장.

python tools/6-2_train_rfdetr.py train --smoke
python tools/6-2_train_rfdetr.py train
python tools/6-2_train_rfdetr.py predict
"""

import argparse
import csv
import gc
from importlib.metadata import distributions, version
from pathlib import Path
from time import perf_counter

from PIL import Image

from detection_experiment import (CLASS_NAMES, DATASET, ROOT, file_hash, hardware, load_manifest,
                                  prediction_bundle, read_json, save_predictions, write_json)
from run_paths import create_run_directory


def train_attempts(run, dataset, epochs, model_factory, clear_memory, resume=None):
    """메모리 부족 때만 유효 배치 크기 16을 유지하며 재시도한다."""
    events = read_json(run / "attempts.json") if (run / "attempts.json").exists() else []
    checkpoint = str(resume) if resume else None
    for batch, accumulation in ((4, 4), (2, 8), (1, 16)):
        attempt = run / f"attempt_{len(events)+1}_batch{batch}"
        attempt.mkdir()
        config = dict(dataset_dir=str(dataset.resolve()), dataset_file="yolo", class_names=CLASS_NAMES,
            output_dir=str(attempt.resolve()), epochs=epochs, batch_size=batch, grad_accum_steps=accumulation,
            lr=1e-4, seed=42, device="cuda", amp_dtype="fp16", num_workers=2,
            multi_scale=False, expanded_scales=False, early_stopping=epochs > 1,
            early_stopping_patience=15, early_stopping_use_ema=True, early_stopping_min_delta=0,
            skip_best_epochs=0, best_model_metric="map", use_ema=True, checkpoint_interval=10,
            tensorboard=True, wandb=False, run_test=False)
        if checkpoint:
            config["resume"] = checkpoint
        write_json(attempt / "requested_config.json", config)
        event = dict(directory=attempt.name, batch_size=batch, grad_accum_steps=accumulation,
                     resume=checkpoint, status="running")
        events.append(event)
        write_json(run / "attempts.json", events)
        model = None
        try:
            model = model_factory()
            model.train(**config)
            if not (attempt / "checkpoint_best_total.pth").is_file():
                raise RuntimeError("학습은 종료됐지만 best 체크포인트가 없습니다")
            event["status"] = "complete"
            write_json(run / "attempts.json", events)
            return attempt
        except RuntimeError as exc:
            event.update(status="failed", error=str(exc))
            write_json(run / "attempts.json", events)
            if "out of memory" not in str(exc).lower() or batch == 1:
                raise
            latest = attempt / "last.ckpt"
            if latest.exists():
                checkpoint = str(latest.resolve())
            print(f"GPU 메모리 부족. batch {batch // 2}로 재시도합니다.", flush=True)
        finally:
            del model
            gc.collect()
            clear_memory()
    raise RuntimeError("사용 가능한 GPU 배치 크기가 없습니다")


def train(args):
    import torch
    from rfdetr import RFDETRSmall

    if version("rfdetr") != "1.12.1":
        raise ValueError("requirements-rfdetr.txt로 RF-DETR 1.12.1을 설치하세요")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU가 없습니다. Colab에서 T4 GPU 런타임을 선택하세요")
    manifest = load_manifest(args.dataset)
    epochs = 1 if args.smoke else 100
    if args.resume:
        if args.resume.suffix != ".ckpt" or not args.resume.is_file():
            raise ValueError("재개에는 optimizer/scheduler가 포함된 last.ckpt가 필요합니다")
        run = args.resume.resolve().parent.parent
        metadata = read_json(run / "experiment.json")
        if metadata["dataset_hash"] != manifest["dataset_hash"] or metadata["epochs"] != epochs:
            raise ValueError("재개할 데이터셋 또는 epoch 설정이 다릅니다")
        if (run / "summary.json").exists():
            raise ValueError("이미 완료된 학습입니다. 새 학습 명령을 실행하세요")
    else:
        run, started = create_run_directory(args.runs / ("smoke" if args.smoke else "rfdetr"))
        metadata = dict(started_at=started, model="RFDETRSmall", resolution=640, epochs=epochs,
            seed=42, dataset_hash=manifest["dataset_hash"], split_hash=manifest["split_hash"],
            class_names=CLASS_NAMES, hardware={**hardware(), "gpu": torch.cuda.get_device_name(0),
                "vram_bytes": torch.cuda.get_device_properties(0).total_memory, "torch": torch.__version__,
                "cuda": torch.version.cuda}, rfdetr=version("rfdetr"))
        write_json(run / "experiment.json", metadata)
        (run / "packages.txt").write_text("\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())), encoding="utf-8")
    print(f"학습 저장 경로 {run}", flush=True)
    attempt = train_attempts(run, args.dataset, epochs,
        lambda: RFDETRSmall(resolution=640, num_classes=6), torch.cuda.empty_cache, args.resume)
    best = attempt / "checkpoint_best_total.pth"
    save_curves(attempt)
    write_json(run / "summary.json", dict(**metadata, best_checkpoint=str(best.relative_to(run)),
        best_sha256=file_hash(best), attempt=attempt.name, status="complete"))
    print(f"학습 완료 {best}", flush=True)


def save_curves(attempt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (attempt / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, fragment, title in zip(axes, ("loss", "mAP"), ("Loss", "Validation mAP")):
        keys = sorted({key for row in rows for key in row if fragment in key and ("epoch" in key or key.startswith(("train/", "val/")))})
        for key in keys:
            points = [(float(row.get("epoch") or 0), float(row[key])) for row in rows if row.get(key)]
            if points:
                axis.plot(*zip(*points), label=key)
        axis.set(title=title, xlabel="Epoch")
        if axis.lines:
            axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(attempt / "learning_curves.png", dpi=150)
    plt.close(figure)


def select_run(runs):
    completed = sorted(p for p in runs.glob("rfdetr_*") if (p / "summary.json").is_file())
    if not completed:
        raise FileNotFoundError("완료된 본 학습이 없습니다. train 명령부터 실행하세요")
    return completed[-1]


def predict(args):
    import numpy as np
    import torch
    from rfdetr import RFDETR

    if version("rfdetr") != "1.12.1":
        raise ValueError("requirements-rfdetr.txt로 RF-DETR 1.12.1을 설치하세요")
    manifest = load_manifest(args.dataset)
    run = args.run or select_run(args.runs)
    metadata = read_json(run / "summary.json")
    if metadata["dataset_hash"] != manifest["dataset_hash"] or metadata["epochs"] == 1:
        raise ValueError("본 학습과 데이터셋이 다릅니다. smoke 모델은 본 비교에 사용하지 않습니다")
    weights = run / metadata["best_checkpoint"]
    if file_hash(weights) != metadata["best_sha256"]:
        raise ValueError("학습 완료 후 체크포인트가 변경됐습니다")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RFDETR.from_checkpoint(str(weights), device=device)
    if list(model.class_names) != CLASS_NAMES:
        raise ValueError(f"모델 클래스 순서가 다릅니다 {model.class_names}")
    records = [r for r in manifest["records"] if r["split"] in ("val", "test")]
    # 초기 CUDA 준비 비용은 처리 시간에서 제외한다.
    with Image.open(args.dataset / records[0]["image"]) as image:
        model.predict(image.convert("RGB"), threshold=.05)
    images = []
    for index, record in enumerate(records):
        result = dict(id=record["id"], split=record["split"], status="ok", predictions=[], time_ms=None, error=None)
        try:
            with Image.open(args.dataset / record["image"]) as source:
                image = source.convert("RGB")
                image.load()
            if device == "cuda":
                torch.cuda.synchronize()
            started = perf_counter()
            detections = model.predict(image, threshold=.05)
            boxes = []
            for bbox, cls, score in zip(detections.xyxy, detections.class_id, detections.confidence):
                # 마지막 no-object 슬롯을 결함 결과에서 제외한다.
                if int(cls) == len(CLASS_NAMES):
                    continue
                bbox = np.clip(bbox, [0, 0, 0, 0], [record["width"], record["height"], record["width"], record["height"]]).tolist()
                if bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                    boxes.append(dict(bbox=bbox, class_id=int(cls), score=float(score)))
            if device == "cuda":
                torch.cuda.synchronize()
            result.update(predictions=boxes, time_ms=(perf_counter()-started)*1000)
        except (OSError, ValueError, RuntimeError) as exc:
            result.update(status="failed", error=str(exc))
            if device == "cuda":
                torch.cuda.empty_cache()
        images.append(result)
        if (index+1) % 50 == 0:
            print(f"검출 {index+1}/{len(records)}", flush=True)
    output, _ = create_run_directory(args.runs / "predictions")
    provenance = dict(training=metadata, weights_sha256=file_hash(weights), minimum_score=.05,
        hardware={**hardware(), "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None})
    bundle = prediction_bundle(manifest, "rfdetr", images, provenance)
    save_predictions(output, bundle, manifest)
    print(f"예측 저장 완료 {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "predict"])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--runs", type=Path, default=ROOT / "outputs/rfdetr")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--run", type=Path, help="검출에 사용할 학습 폴더. 생략하면 최신 본 학습")
    args = parser.parse_args()
    if args.command == "predict" and (args.resume or args.smoke):
        parser.error("--resume과 --smoke는 train에서 사용합니다")
    (train if args.command == "train" else predict)(args)


if __name__ == "__main__":
    main()
