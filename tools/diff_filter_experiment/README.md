# 템플릿 차이 후처리 필터 (실험)

YOLO가 결함이라고 한 상자 안을 정상 기준 영상(temp)과 비교해, 차이가 거의 없으면 지웁니다.
처음 보는 기판의 정상 구멍을 결함으로 잡는 오탐을 줄이려는 실험입니다.

이 폴더는 다른 코드가 불러오지 않습니다. 필요 없으면 **폴더째 지워도 됩니다.**
결과는 `outputs/diff_filter_experiment/`에만 저장합니다.

## 실행

프로젝트 루트에서 실행합니다. 학습 결과 없이 동작만 확인할 때:

```powershell
python tools/diff_filter_experiment/1_diff_filter.py --self-check --dataset dataset/DeepPCB-resplit/warped_inverse_H
```

YOLO 예측(6-4 `predict` 결과)을 Drive에서 내려받은 뒤:

```powershell
python tools/diff_filter_experiment/1_diff_filter.py --dataset dataset/DeepPCB-resplit/warped_inverse_H --predictions outputs/yolo_resplit_experiment/training/warped_inverse_H/predictions_날짜시간/predictions.json
```

`aligned_H`로 학습한 결과는 `--dataset`도 `aligned_H`로 바꿉니다.

## 규칙

- temp는 3-2의 **자동** AKAZE H(`diagnosis.json`)로만 맞춥니다. 정답 H와 수동 보정 H는 쓰지 않습니다.
- 자동 정합에 실패한 이미지는 필터를 건너뛰고 YOLO 결과를 그대로 둡니다(`skipped.csv`).
- confidence 임계값, 최소 차이 픽셀 수, 정렬 허용 오차(1~3px)는 **val에서만** 고르고 test에 그대로 적용합니다.
- val에서 필터가 이득이 없으면 필터를 쓰지 않습니다(기준선과 같은 설정).
- 채점은 `6-3_compare_detectors.py`와 같은 함수(IoU 0.3, 종류 일치)를 씁니다.
- `aligned_H` 데이터셋은 만들 때 수동 보정 H를 쓴 정합 영상이 val·test 29장 있습니다. 출력에 장수를 표시합니다.

## 결과 파일

| 파일 | 내용 |
|---|---|
| `summary.json` | 고른 설정, 필터 전후 val·test 지표, 건너뛴 이미지 |
| `comparison.csv` | 필터 전후 TP·FP·FN·F1 (전체와 결함 종류별) |
| `val_trials.csv` | val에서 시험한 모든 설정의 점수 |
| `skipped.csv` | 필터를 건너뛴 이미지와 이유 |
| `predictions.json` | 필터로 지운 상자를 뺀 예측 (6-3으로 다시 채점 가능) |
