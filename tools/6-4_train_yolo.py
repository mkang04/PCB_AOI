"""YOLO 학습 및 공통 val/test 검출 결과 저장.

6-2_train_rfdetr.py와 같은 공통 데이터셋(DeepPCB-warped-detection)과 결과 형식을 사용한다.

python tools/6-4_train_yolo.py train --smoke
python tools/6-4_train_yolo.py train
python tools/6-4_train_yolo.py train --stable   # 점수 튐을 줄이는 학습 설정
python tools/6-4_train_yolo.py predict
"""

import argparse
from importlib.metadata import distributions, version
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from detection_experiment import (CLASS_NAMES, DATASET, ROOT, file_hash, hardware, load_manifest,
                                  prediction_bundle, read_json, save_predictions, write_json)
from run_paths import create_run_directory

MINIMUM_SCORE = .05

# --stable: val 점수가 한 epoch만 크게 튀고 그 epoch가 best로 뽑히는 현상을 줄이는 학습 설정.
# 기본 학습(옵션 없음)은 기존 비교 결과와 같은 조건을 유지한다.
STABLE_CONFIG = dict(
    optimizer="AdamW",   # auto면 lr0를 무시하므로 직접 지정한다
    lr0=0.001,           # auto가 고르던 값(0.002*5/(4+클래스 6개))과 같게 두고 스케줄만 바꾼다
    cos_lr=True,         # 끝으로 갈수록 학습률을 부드럽게 줄인다
    patience=40,         # 한 번 튄 epoch 뒤 15 epoch 만에 멈추지 않게 한다
    close_mosaic=15,     # 마지막 15 epoch는 모자이크 없이 실제 영상으로 마무리한다
    hsv_h=0.0, hsv_s=0.0,  # 흑백 영상이라 색상·채도 변형은 의미 없다
    flipud=0.5,          # 위아래 뒤집기 추가 (좌우 뒤집기는 기본 0.5 유지)
)


def gpu_info(torch):
    return {**hardware(), "gpu": torch.cuda.get_device_name(0),
            "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
            "torch": torch.__version__, "cuda": torch.version.cuda}


def train(args):
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU가 없습니다. Colab에서 T4 GPU 런타임을 선택하세요")
    manifest = load_manifest(args.dataset)
    epochs = 1 if args.smoke else args.epochs
    if args.resume:
        # 중단된 학습 재개: <run>/train/weights/last.pt
        if args.resume.name != "last.pt" or not args.resume.is_file():
            raise ValueError("재개에는 weights/last.pt 경로가 필요합니다")
        run = args.resume.resolve().parents[2]
        metadata = read_json(run / "experiment.json")
        if metadata["dataset_hash"] != manifest["dataset_hash"]:
            raise ValueError("재개할 학습과 데이터셋이 다릅니다")
        if (run / "summary.json").exists():
            raise ValueError("이미 완료된 학습입니다. 새 학습 명령을 실행하세요")
        print(f"학습 재개 {run}", flush=True)
        results = YOLO(str(args.resume)).train(resume=True)
    else:
        run, started = create_run_directory(args.runs / ("smoke" if args.smoke else "yolo"))
        # 비교 조건: train으로 학습, val로 best 선택(Ultralytics fitness), test는 학습 중 사용하지 않음
        config = dict(data=str((args.dataset / "data.yaml").resolve()), epochs=epochs, imgsz=640,
                      batch=args.batch, seed=42, deterministic=True, patience=15, device=0, workers=2,
                      amp=True, project=str(run.resolve()), name="train", exist_ok=False,
                      save_period=10, plots=True, val=True)
        if args.stable:
            config.update(STABLE_CONFIG)
        metadata = dict(started_at=started, model=args.model, resolution=640, epochs=epochs, seed=42,
                        stable=args.stable,
                        dataset_hash=manifest["dataset_hash"], split_hash=manifest["split_hash"],
                        class_names=CLASS_NAMES, hardware=gpu_info(torch),
                        ultralytics=version("ultralytics"), config=config)
        write_json(run / "experiment.json", metadata)
        (run / "packages.txt").write_text("\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())), encoding="utf-8")
        print(f"학습 저장 경로 {run}", flush=True)
        results = YOLO(args.model).train(**config)
    best = run / "train/weights/best.pt"
    if not best.is_file():
        raise RuntimeError(f"학습은 종료됐지만 best.pt가 없습니다 {best}")
    write_json(run / "summary.json", dict(**metadata, best_checkpoint=str(best.relative_to(run)),
        best_sha256=file_hash(best), val_metrics=getattr(results, "results_dict", None), status="complete"))
    print(f"학습 완료 {best}", flush=True)


def select_run(runs):
    completed = sorted(p for p in runs.glob("yolo_*") if (p / "summary.json").is_file())
    if not completed:
        raise FileNotFoundError("완료된 본 학습이 없습니다. train 명령부터 실행하세요")
    return completed[-1]


def read_image(path):
    # 회색조 PNG를 YOLO 입력용 3채널 BGR로 읽는다(파일 읽기는 처리 시간에서 제외).
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"이미지를 읽지 못했습니다 {path}")
    return image


def load_detector(run, manifest):
    """완료된 학습 폴더의 best.pt를 검증해 불러온다. 반환: (model, metadata, weights, device).

    predict 명령과 대시보드(gui/)가 함께 쓴다.
    """
    import torch
    from ultralytics import YOLO

    metadata = read_json(run / "summary.json")
    if metadata["dataset_hash"] != manifest["dataset_hash"] or metadata["epochs"] == 1:
        raise ValueError("본 학습과 데이터셋이 다릅니다. smoke 모델은 본 비교에 사용하지 않습니다")
    weights = run / metadata["best_checkpoint"]
    if file_hash(weights) != metadata["best_sha256"]:
        raise ValueError("학습 완료 후 체크포인트가 변경됐습니다")
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    if [model.names[i] for i in sorted(model.names)] != CLASS_NAMES:
        raise ValueError(f"모델 클래스 순서가 다릅니다 {model.names}")
    return model, metadata, weights, device


def detect(model, image, device):
    """영상 한 장 검출. 반환: (신뢰도 MINIMUM_SCORE 이상 BBox 목록, 처리 시간 ms).

    BBox는 영상 크기 안으로 자르고 넓이가 0인 것은 뺀다. 처리 시간에 파일 읽기는 포함하지 않는다.
    """
    import torch

    options = dict(conf=MINIMUM_SCORE, imgsz=640, device=device, verbose=False)
    height, width = image.shape[:2]
    if device == 0:
        torch.cuda.synchronize()
    started = perf_counter()
    detection = model.predict(image, **options)[0].boxes
    boxes = []
    limit = [width, height, width, height]
    for bbox, cls, score in zip(detection.xyxy.cpu().numpy(), detection.cls.cpu().numpy(),
                                detection.conf.cpu().numpy()):
        bbox = np.clip(bbox, 0, limit).tolist()
        if bbox[0] < bbox[2] and bbox[1] < bbox[3]:
            boxes.append(dict(bbox=bbox, class_id=int(cls), score=float(score)))
    if device == 0:
        torch.cuda.synchronize()
    return boxes, (perf_counter()-started)*1000


def predict(args):
    import torch

    manifest = load_manifest(args.dataset)
    run = args.run or select_run(args.runs)
    model, metadata, weights, device = load_detector(run, manifest)
    records = [r for r in manifest["records"] if r["split"] in ("val", "test")]
    # 초기 CUDA 준비 비용은 처리 시간에서 제외한다.
    detect(model, read_image(args.dataset / records[0]["image"]), device)
    images = []
    for index, record in enumerate(records):
        result = dict(id=record["id"], split=record["split"], status="ok", predictions=[], time_ms=None, error=None)
        try:
            image = read_image(args.dataset / record["image"])
            if image.shape[:2] != (record["height"], record["width"]):
                raise ValueError(f"영상 크기가 manifest와 다릅니다 {image.shape[:2]}")
            boxes, time_ms = detect(model, image, device)
            result.update(predictions=boxes, time_ms=time_ms)
        except (OSError, ValueError, RuntimeError) as exc:
            result.update(status="failed", error=str(exc))
            if device == 0:
                torch.cuda.empty_cache()
        images.append(result)
        if (index+1) % 50 == 0:
            print(f"검출 {index+1}/{len(records)}", flush=True)
    output, _ = create_run_directory(args.runs / "predictions")
    provenance = dict(model=metadata["model"], training=metadata, weights_sha256=file_hash(weights),
        minimum_score=MINIMUM_SCORE, ultralytics=version("ultralytics"),
        hardware={**hardware(), "device": "cuda" if device == 0 else "cpu",
                  "gpu": torch.cuda.get_device_name(0) if device == 0 else None})
    bundle = prediction_bundle(manifest, "yolo", images, provenance)
    save_predictions(output, bundle, manifest)
    print(f"예측 저장 완료 {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "predict"])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--runs", type=Path, default=ROOT / "outputs/yolo")
    parser.add_argument("--model", default="yolo11s.pt", help="사전학습 가중치. 기본 YOLO11 Small")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16, help="GPU 메모리 부족 시 8 또는 4로 낮춘다")
    parser.add_argument("--smoke", action="store_true", help="1 epoch 동작 확인. 비교에는 사용하지 않음")
    parser.add_argument("--resume", type=Path, help="중단된 학습의 train/weights/last.pt")
    parser.add_argument("--stable", action="store_true",
                        help="점수 튐을 줄이는 학습 설정(STABLE_CONFIG) 사용. 기존 비교 결과와는 조건이 다르다")
    parser.add_argument("--run", type=Path, help="검출에 사용할 학습 폴더. 생략하면 최신 본 학습")
    args = parser.parse_args()
    if args.command == "predict" and (args.resume or args.smoke or args.stable):
        parser.error("--resume, --smoke, --stable은 train에서 사용합니다")
    if args.resume and args.stable:
        parser.error("재개는 처음 학습한 설정을 그대로 쓰므로 --stable을 함께 쓸 수 없습니다")
    (train if args.command == "train" else predict)(args)


if __name__ == "__main__":
    main()
