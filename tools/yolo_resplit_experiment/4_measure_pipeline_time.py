"""최종 검사 시스템(AKAZE 정합 → YOLO11s)의 영상 1장 처리 시간을 한 환경에서 처음부터 끝까지 잰다.

docs/6-5 5절 시스템과 같은 흐름이다.
  1) 검사 영상(warped)과 기준(temp)을 AKAZE로 정합한다 (3-2와 같은 설정·같은 diagnose 함수).
  2) 정합 status가 ok이면 정합 영상을 만들어 aligned_H 모델로, 아니면 warped 영상 그대로 warped_inverse_H 모델로 검출한다.
  3) aligned 결과 상자는 H⁻¹로 검사 영상 좌표에 되돌리고 confidence 0.6 이상만 남긴다.
파일 읽기는 시간에서 빼고 따로 기록한다. GPU에서는 YOLO 앞뒤로 torch.cuda.synchronize()를 한다(6-4 detect).
사람이 승인·수동 보정한 정합은 실제 무인 검사에서 쓸 수 없으므로, 배정은 이번 실행의 자동 정합 결과로만 정한다.
manifest 배정(6-5 표)과 다른 영상 수는 summary에 따로 기록한다.

Colab(GPU) 사용 순서
  [로컬 PC] python tools/yolo_resplit_experiment/4_measure_pipeline_time.py pack
           → outputs/yolo_resplit_experiment/timing_bundle.zip 생성(test 영상·모델·manifest·tools만)
  [Colab]  런타임 유형을 T4 GPU로 바꾸고 zip을 올린 뒤
           !unzip -q timing_bundle.zip -d PCB_AOI
           %cd /content/PCB_AOI
           !pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
           !pip install opencv-contrib-python==5.0.0.93 "ultralytics>=8.3.0"
           (런타임 다시 시작 후) %cd /content/PCB_AOI
           !python tools/yolo_resplit_experiment/4_measure_pipeline_time.py run
           → outputs/yolo_resplit_experiment/timing_날짜시간/ 폴더를 내려받는다.
  `!cd`는 그 줄의 셸에서만 바뀌고 다음 셀에 남지 않으므로 폴더 이동은 반드시 `%cd`로 한다.
  런타임을 다시 시작하면 /content로 돌아가므로 `%cd`를 다시 실행한다.
  OpenCV 5 contrib의 xfeatures2d.AKAZE_create가 필요하다(3-2와 같은 정합 결과를 내기 위해). 설치 후 런타임을 다시 시작해야 할 수 있다.
"""

import argparse
import csv
import importlib
import platform
import statistics
import sys
import zipfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from detection_experiment import CLASS_NAMES, ROOT, file_hash, load_manifest, read_json, transform_box, write_json
from run_paths import create_run_directory, latest_run

registration = importlib.import_module("3-2_akaze_registration")
yolo = importlib.import_module("6-4_train_yolo")
evaluation = importlib.import_module("6-3_compare_detectors")

CONFIDENCE = .6     # 6-5 시스템과 같은 값(val에서 선택)
DATASET = ROOT / "dataset/DeepPCB-resplit"
RUNS = ROOT / "outputs/yolo_resplit_experiment/training"
ORIGINALS = ROOT / "dataset/DeepPCB/PCBData"
WARPED_LABELS = ROOT / "dataset/warped_persp0/labels"
REGISTRATION = ROOT / "outputs/akaze_inspection/registration_ratio080_rotation15_20261120_143234_550933"
VARIANTS = ("warped_inverse_H", "aligned_H")
# ultralytics를 불러오면 cv2.setNumThreads(0)으로 OpenCV가 1스레드가 된다. 정합 기록(3-2)과 같은 조건으로 되돌리려고 기본값을 저장한다.
OPENCV_DEFAULT_THREADS = cv2.getNumThreads()
STAGES = ("registration_ms", "warp_ms", "yolo_ms", "post_ms", "total_ms")


def registration_settings(path):
    """데이터셋을 만든 정합 실행의 설정을 그대로 쓴다(summary.json의 config)."""
    config = read_json(path / "summary.json")["config"]
    keys = ("nfeatures", "threshold", "ratio", "ransac", "cycle_threshold", "reference",
            "cross_check", "bidirectional_ratio", "cycle_check", "local_grid")
    settings = {key: config[key] for key in keys}
    if settings["reference"] != "temp" or settings["local_grid"]:
        raise ValueError("temp 기준, 칸별 보정 없음(local_grid 0) 정합만 지원합니다")
    return settings


def test_records(dataset, split):
    """두 데이터셋의 같은 split 기록. 반환: {id: (warped 기록, aligned 기록)}."""
    manifests = {v: load_manifest(dataset / v, verify_files=False) for v in VARIANTS}
    if manifests["warped_inverse_H"]["split_hash"] != manifests["aligned_H"]["split_hash"]:
        raise ValueError("두 데이터셋의 split이 다릅니다")
    by_id = {v: {r["id"]: r for r in m["records"] if r["split"] == split} for v, m in manifests.items()}
    if by_id["warped_inverse_H"].keys() != by_id["aligned_H"].keys():
        raise ValueError("두 데이터셋의 ID가 다릅니다")
    return manifests, {key: (by_id["warped_inverse_H"][key], by_id["aligned_H"][key])
                       for key in sorted(by_id["warped_inverse_H"])}


def read_gray(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"이미지를 읽지 못했습니다 {path}")
    return image


def load_inputs(record, dataset, originals, warped_labels):
    """파일 읽기(시간 제외): 검사 영상(warped), 기준 temp, 흰 영상 판정용 원본 test (3-2와 같은 입력)."""
    if file_hash(dataset / "warped_inverse_H" / record["image"]) != record["image_sha256"]:
        raise ValueError(f"{record['id']} 검사 영상이 manifest와 다릅니다")
    meta = read_json(warped_labels / f"{record['id']}.json")
    return (read_gray(dataset / "warped_inverse_H" / record["image"]),
            read_gray(originals / meta["src_temp"]), read_gray(originals / meta["src_test"]))


def inspect(moving, reference, test_image, detector, settings, models, confidence=CONFIDENCE):
    """영상 1장 검사. 반환: (단계별 시간 dict, 배정 모델, 정합 기록, 검사 영상 좌표 상자 목록).

    confidence 미만 상자는 버린다. 대시보드(gui/)는 전체 후보를 보여주려고 confidence=0으로 부른다.
    """
    times = {}
    started = perf_counter()
    record, state = registration.diagnose(moving, reference, detector, settings)
    registration.apply_white_policy(record, test_image)
    times["registration_ms"] = (perf_counter() - started) * 1000

    mark = perf_counter()
    matrix = state["matrix"]
    use_aligned = record["status"] == "ok" and matrix is not None and abs(np.linalg.det(matrix)) >= 1e-10
    if use_aligned:
        image = cv2.warpPerspective(moving, matrix, (reference.shape[1], reference.shape[0]), borderValue=255)
    else:
        image = moving
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)     # 6-4 read_image(IMREAD_COLOR)와 같은 3채널 입력
    times["warp_ms"] = (perf_counter() - mark) * 1000

    model_name = "aligned_H" if use_aligned else "warped_inverse_H"
    model = models[model_name]
    boxes, times["yolo_ms"] = yolo.detect(model["model"], image, model["device"])

    mark = perf_counter()
    height, width = moving.shape
    inverse = np.linalg.inv(matrix) if use_aligned else None
    result = []
    for box in boxes:
        if box["score"] < confidence:
            continue
        bbox = box["bbox"] if inverse is None else transform_box(box["bbox"], inverse, width, height)
        if bbox is not None:
            result.append({**box, "bbox": bbox})
    times["post_ms"] = (perf_counter() - mark) * 1000
    times["total_ms"] = (perf_counter() - started) * 1000
    return times, model_name, record, result


def stats(values):
    ordered = sorted(values)
    return dict(mean=statistics.fmean(ordered), median=statistics.median(ordered),
                p95=float(np.percentile(ordered, 95)), min=ordered[0], max=ordered[-1])


def environment(models):
    import torch
    info = dict(platform=platform.platform(), cpu=platform.processor() or platform.machine(),
                python=platform.python_version(), opencv=cv2.__version__, opencv_threads=cv2.getNumThreads(),
                numpy=np.__version__, torch=torch.__version__, ultralytics=version("ultralytics"),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    info["yolo_device"] = {name: str(m["device"]) for name, m in models.items()}
    return info


def run(args):
    settings = registration_settings(args.registration)
    factory = getattr(getattr(cv2, "xfeatures2d", None), "AKAZE_create", None)
    if factory is None:
        raise SystemExit("OpenCV 5 contrib의 xfeatures2d.AKAZE_create가 필요합니다 (opencv-contrib-python==5.0.0.93)")
    import torch
    if args.require_gpu and not torch.cuda.is_available():
        raise SystemExit("CUDA GPU가 없습니다. Colab에서 T4 GPU 런타임을 선택하거나 --allow-cpu를 쓰세요")
    akaze = factory(threshold=settings["threshold"], max_points=settings["nfeatures"])
    manifests, records = test_records(args.dataset, args.split)
    if args.limit:
        records = dict(list(records.items())[:args.limit])
    models = {}
    for variant in VARIANTS:
        run_dir = latest_run(args.runs / variant / "yolo")
        model, metadata, weights, device = yolo.load_detector(run_dir, manifests[variant])
        models[variant] = dict(model=model, device=device, run=str(run_dir), weights_sha256=metadata["best_sha256"])
    options = argparse.Namespace(**settings)
    threads_after_yolo = cv2.getNumThreads()
    cv2.setNumThreads(OPENCV_DEFAULT_THREADS if args.opencv_threads is None else args.opencv_threads)
    print(f"OpenCV 스레드 {cv2.getNumThreads()} (기본 {OPENCV_DEFAULT_THREADS}, ultralytics 로드 후 {threads_after_yolo})",
          flush=True)

    print(f"영상 {len(records)}장 파일 읽기", flush=True)
    inputs = {}
    for key, (warped, _) in records.items():
        started = perf_counter()
        inputs[key] = load_inputs(warped, args.dataset, args.originals, args.warped_labels)
        inputs[key] = (*inputs[key], (perf_counter() - started) * 1000)

    # 준비 비용(CUDA 초기화·첫 추론)을 빼기 위해 두 모델 모두 먼저 돌린다.
    blank = np.full((640, 640, 3), 255, np.uint8)
    for model in models.values():
        for _ in range(args.warmup):
            yolo.detect(model["model"], blank, model["device"])
    for key in list(records)[:args.warmup]:
        inspect(*inputs[key][:3], akaze, options, models)

    rows, routed, scores = [], Counter(), []
    for repeat in range(args.repeat):
        for index, (key, (warped, aligned)) in enumerate(records.items()):
            moving, reference, test_image, read_ms = inputs[key]
            times, model_name, record, boxes = inspect(moving, reference, test_image, akaze, options, models)
            # 6-5 manifest 배정: 수동 보정은 예비, 나머지 자동(사람 승인 포함)은 aligned
            expected = "warped_inverse_H" if aligned["alignment"]["method"] == "manual" else "aligned_H"
            same_h = None
            if model_name == "aligned_H" and aligned["alignment"]["method"] == "automatic":
                same_h = bool(np.allclose(record["H"], aligned["alignment"]["H"]))
            if repeat == 0:
                routed[model_name] += 1
                scores.append(evaluation.evaluate_image(boxes, warped["truth"], .3))
            rows.append(dict(repeat=repeat, id=key, model=model_name, manifest_model=expected,
                             route_match=model_name == expected, same_H=same_h,
                             status=record["status"], reason=record.get("reason"),
                             boxes=len(boxes), read_ms=read_ms, **times))
            if (index + 1) % 50 == 0:
                print(f"[{repeat + 1}/{args.repeat}] {index + 1}/{len(records)}", flush=True)

    output, started = create_run_directory(args.output)
    with (output / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(started_at=started, split=args.split, images=len(records), repeat=args.repeat,
                   warmup=args.warmup, confidence=CONFIDENCE, environment=environment(models),
                   registration=dict(source=str(args.registration), settings=settings),
                   models={k: dict(run=v["run"], weights_sha256=v["weights_sha256"]) for k, v in models.items()},
                   routes=dict(routed),
                   route_mismatch=[r["id"] for r in rows if r["repeat"] == 0 and not r["route_match"]],
                   different_H=[r["id"] for r in rows if r["repeat"] == 0 and r["same_H"] is False],
                   accuracy_iou03=evaluation.aggregate(scores)["classification"],
                   timing_note="파일 읽기 제외. total = 정합 + 정합 영상 생성 + YOLO(전처리·추론·후처리) + 좌표 복원",
                   time_ms={stage: stats([r[stage] for r in rows]) for stage in (*STAGES, "read_ms")},
                   time_ms_by_model={name: {stage: stats([r[stage] for r in rows if r["model"] == name])
                                            for stage in STAGES}
                                     for name in VARIANTS if any(r["model"] == name for r in rows)})
    write_json(output / "summary.json", summary)
    total = summary["time_ms"]["total_ms"]
    print(f"배정 {dict(routed)}, manifest와 다른 배정 {len(summary['route_mismatch'])}장, "
          f"F1(IoU 0.3) {summary['accuracy_iou03']['f1']:.4f}")
    for stage in STAGES:
        value = summary["time_ms"][stage]
        print(f"{stage:16s} 평균 {value['mean']:7.1f}  중앙값 {value['median']:7.1f}  P95 {value['p95']:7.1f} ms")
    print(f"처리량 약 {1000 / total['mean']:.1f}장/초 · 장치 {summary['environment']['gpu'] or 'CPU'}")
    print(f"Saved: {output}")


def pack(args):
    """Colab에 올릴 최소 파일만 zip으로 묶는다(프로젝트 루트 기준 상대 경로 유지)."""
    _, records = test_records(args.dataset, args.split)
    files = set(TOOLS.rglob("*.py"))
    files |= {args.registration / "summary.json"}
    for variant in VARIANTS:
        files.add(args.dataset / variant / "manifest.json")
        run_dir = latest_run(args.runs / variant / "yolo")
        metadata = read_json(run_dir / "summary.json")
        files |= {run_dir / "summary.json", run_dir / metadata["best_checkpoint"]}
    for key, (warped, _) in records.items():
        meta = read_json(args.warped_labels / f"{key}.json")
        files |= {args.dataset / "warped_inverse_H" / warped["image"], args.warped_labels / f"{key}.json",
                  args.originals / meta["src_temp"], args.originals / meta["src_test"]}
    files = {f for f in files if "__pycache__" not in f.parts}
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise SystemExit(f"없는 파일 {len(missing)}개: {missing[:5]}")
    args.zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(files):
            bundle.write(path, path.resolve().relative_to(ROOT.resolve()).as_posix())
    print(f"{len(files)}개 파일, {args.zip.stat().st_size / 2**20:.1f} MB: {args.zip}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack"))
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--runs", type=Path, default=RUNS, help="training/<variant>/yolo_* 학습 폴더의 상위 폴더")
    parser.add_argument("--originals", type=Path, default=ORIGINALS, help="DeepPCB PCBData (temp·test 원본)")
    parser.add_argument("--warped-labels", type=Path, default=WARPED_LABELS)
    parser.add_argument("--registration", type=Path, default=REGISTRATION, help="정합 설정을 가져올 3-2 실행 폴더")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--limit", type=int, default=0, help="앞에서부터 N장만 (점검용)")
    parser.add_argument("--repeat", type=int, default=3, help="전체 영상을 반복 측정할 횟수")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--allow-cpu", dest="require_gpu", action="store_false")
    parser.add_argument("--opencv-threads", type=int, help="정합에 쓸 OpenCV 스레드 수 (기본: ultralytics 로드 전 OpenCV 기본값)")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/yolo_resplit_experiment/timing")
    parser.add_argument("--zip", type=Path, default=ROOT / "outputs/yolo_resplit_experiment/timing_bundle.zip")
    args = parser.parse_args()
    if args.limit < 0 or args.repeat < 1 or args.warmup < 0:
        parser.error("--limit은 0 이상, --repeat은 1 이상, --warmup은 0 이상이어야 합니다")
    run(args) if args.command == "run" else pack(args)


if __name__ == "__main__":
    main()
