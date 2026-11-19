# 6-4. YOLO 버전 비교 (test 499장): YOLOv8s · YOLO11s · YOLO26s

[6-3](6-3_detector_comparison_results_test499.md)에서 RF, RF-DETR, YOLO11s 가운데 YOLO11s가 가장 좋았다. 이어서 같은 크기(s)의 YOLO 세 버전을 같은 조건으로 학습해 비교했다. YOLOv8s와 YOLO11s는 본인이, YOLO26s는 팀원이 학습했다.

## 0. 비교 조건

| 항목 | 내용 |
|---|---|
| 데이터셋 | `DeepPCB-warped-detection`: train 850 / val 150 / test 499. `dataset_hash 85623b06…02b4e`로 세 결과 모두 일치 |
| 학습 조건 (세 버전 동일) | COCO 사전학습 가중치에서 시작. 이미지 640, batch 16, 최대 100 epoch, patience 15, seed 42, Colab Tesla T4, Ultralytics 8.4.215 |
| best 모델 선택 | val 150장의 mAP50-95가 가장 높은 epoch (Ultralytics 기본) |
| 평가 지표 | test 499장 micro F1. IoU 0.3 이상이고 **결함 종류도 같아야** 정답 |
| confidence 기준 | val 150장에서 F1이 가장 높은 값을 고름 |
| 비교 실행 | `python tools/6-3_compare_detectors.py compare --predictions <v8s> <11s> <26s> --output outputs/detector_comparison/yolo_versions` |
| 결과 폴더 | `outputs/detector_comparison/yolo_versions_20261119_123821_083440/`. `report.html`에서 오류 예시를 볼 수 있다 |
| 그래프 생성 | `python tools/6-5_plot_comparison.py --comparison <결과 폴더> --yolo-run <v8s 학습> <11s 학습> <26s 학습> --output docs/images/6-4` |

사용한 파일:

| 모델 | 추론 결과 | 학습 폴더 |
|---|---|---|
| YOLOv8s | `outputs/yolov8s/predictions_20261119_120244_051952/` | `outputs/yolov8s/yolo_20261119_114920_711346/` |
| YOLO11s | `outputs/yolo/predictions_20261118_154137_264666/` | `outputs/yolo/yolo_20261118_151836_584566/` |
| YOLO26s | `outputs/yolo26s/predictions_20261119_122006_964949/` | `outputs/yolo26s/yolo_20261119_120952_632013/` (`weights`, `experiment.json`, `packages.txt` 없음. 학습 설정은 `summary.json`과 `train/args.yaml`로 확인) |

세 결과 모두 추론에 쓴 모델과 학습 폴더의 `best.pt`가 같음을 해시로 확인했다.

## 1. 한눈에 보는 결론

- **YOLO11s(0.933)와 YOLOv8s(0.932)는 사실상 같은 성능이다.**
  - test F1 차이는 0.001이다.
  - confidence 기준을 고른 val에서는 오히려 YOLOv8s가 조금 높았다(0.952 대 0.949).
  - YOLO11s는 결함을 조금 덜 놓치고(FN 202 대 216), YOLOv8s는 조금 덜 잘못 잡는다(FP 211 대 219).
- **YOLO26s는 F1 0.923으로 약 0.01 낮다.** 원인은 대부분 **놓친 결함**이다(FN 270개). 특히 **open(끊김)**을 71개 놓쳤다.
- **YOLO26s는 12 epoch에서 best가 나오고 27 epoch에서 조기 종료됐다.** 셋 중 가장 일찍 멈췄다. 그래서 이번 결과는 "같은 학습 조건에서는 YOLO11s ≈ YOLOv8s > YOLO26s"까지만 말할 수 있다. YOLO26이 원래 더 약한 모델이라는 결론은 아니다(7절).
- **처리 속도는 세 모델 모두 10~13ms로 비슷하다**(5절).

## 2. 전체 성능 (test 499장, IoU 0.3, 결함 종류 일치)

| 모델 | F1 | Precision | Recall | 놓친 결함 (FN) | 잘못 잡은 것 (FP) | confidence 기준 | 처리 시간 (T4) |
|---|---|---|---|---|---|---|---|
| **YOLO11s** | **0.933** | 0.930 | **0.935** | **202** | 219 | 0.45 | **10.6ms** |
| YOLOv8s | 0.932 | **0.933** | 0.931 | 216 | 211 | 0.55 | 10.7ms |
| YOLO26s | 0.923 | 0.932 | 0.914 | 270 | **209** | 0.50 | 12.5ms |

- 전체 정답 박스는 3,129개다.
- 세 모델 모두 처리에 실패한 이미지는 없다.

![전체 지표](images/6-4/fig1_overall.png)

### 놓친 결함과 잘못 잡은 것

![FN과 FP](images/6-4/fig2_errors.png)

- 잘못 잡은 것(FP)은 셋이 209~219개로 거의 같다.
- 차이는 **놓친 결함(FN)**에서 난다. YOLO26s는 YOLO11s보다 68개 더 놓쳤다.

## 3. 박스 위치 기준을 엄격하게 하면 (IoU 0.3 → 0.5)

![IoU 기준별 F1](images/6-4/fig3_iou.png)

| 모델 | IoU 0.3 | IoU 0.5 | 변화 |
|---|---|---|---|
| YOLO11s | 0.933 | 0.932 | −0.001 |
| YOLOv8s | 0.932 | 0.927 | −0.005 |
| YOLO26s | 0.923 | 0.919 | −0.004 |

세 버전 모두 박스를 결함에 잘 맞게 그린다. RF(AKAZE)는 같은 비교에서 0.101이 떨어졌다(6-3 문서). 그에 비하면 세 버전의 차이는 아주 작다. 그래도 YOLO11s가 기준을 높였을 때 가장 덜 떨어진다.

## 4. 결함 종류별 성능

![결함 종류별 F1](images/6-4/fig4_per_class.png)

| 결함 | YOLOv8s | YOLO11s | YOLO26s | 내용 |
|---|---|---|---|---|
| open (끊김) | 0.937 | **0.945** | 0.901 | YOLO26s가 크게 뒤처짐. 놓친 것: 26s 71개, v8s 28개, 11s 17개 |
| short (붙음) | 0.854 | **0.863** | 0.859 | **세 버전 모두 가장 약함** |
| mousebite (갉아먹힘) | 0.950 | **0.951** | 0.945 | |
| spur (돌기) | **0.949** | 0.948 | 0.932 | |
| copper (구리 찌꺼기) | 0.952 | 0.953 | **0.954** | 셋이 거의 같음 |
| pin-hole (작은 구멍) | 0.945 | 0.931 | **0.949** | YOLO11s는 잘못 잡은 것이 56개로 많음 |

결함 종류별 세부 수치 (TP / FP / FN):

| 결함 | YOLOv8s | YOLO11s | YOLO26s |
|---|---|---|---|
| open | 629 / 57 / 28 | 640 / 58 / 17 | 586 / 58 / 71 |
| short | 413 / 79 / 62 | 409 / 64 / 66 | 405 / 63 / 70 |
| mousebite | 540 / 14 / 43 | 550 / 24 / 33 | 536 / 15 / 47 |
| spur | 449 / 15 / 33 | 445 / 12 / 37 | 442 / 25 / 40 |
| copper | 427 / 7 / 36 | 426 / 5 / 37 | 430 / 8 / 33 |
| pin-hole | 455 / 39 / 14 | 457 / 56 / 12 | 460 / 40 / 9 |

- **YOLO26s가 뒤처진 가장 큰 이유는 open(끊김)이다.** 세 모델의 F1 차이 대부분이 이 결함에서 나온다.
- **short(붙음)는 버전과 상관없이 가장 약하다.** 6-3의 RF, RF-DETR 비교에서도 같았다. 모델을 바꾸는 것보다 데이터 쪽 원인을 먼저 살펴볼 필요가 있다.

## 5. 처리 속도

![처리 시간](images/6-4/fig5_time.png)

- 세 모델 모두 같은 종류의 GPU(Colab Tesla T4)에서 쟀다.
- 하지만 **각각 다른 날, 다른 Colab에서 잰 값**이다. 1~2ms 차이는 Colab 상태에 따라 바뀔 수 있으므로, 속도는 비슷하다고 보는 것이 맞다.
- 시간에는 전처리, 추론, 후처리가 포함되고, 파일 읽기는 빠져 있다.

## 6. confidence 기준값 고르기 (val 150장)

![confidence 기준별 F1](images/6-4/fig6_threshold.png)

| 모델 | 선택한 기준 | val F1 |
|---|---|---|
| YOLOv8s | 0.55 | 0.952 |
| YOLO11s | 0.45 | 0.949 |
| YOLO26s | 0.50 | 0.946 |

- 세 버전 모두 기준값 0.3~0.65 구간에서 F1이 거의 평평하다. 기준값을 조금 바꿔도 성능이 크게 달라지지 않는다.
- val에서는 YOLOv8s가 가장 높고 test에서는 YOLO11s가 가장 높다. 둘의 순위가 바뀐다는 점에서도 두 모델의 차이는 의미 있는 수준이 아니다.

## 7. 학습 과정 비교

### 학습 결과 요약

| 모델 | 종료 epoch | best epoch | val Precision | val Recall | val mAP50 | val mAP50-95 | 학습 시간 |
|---|---|---|---|---|---|---|---|
| YOLOv8s | 34 | 19 | 0.965 | 0.944 | **0.984** | 0.714 | 약 9분 |
| YOLO11s | 44 | 29 | 0.969 | 0.929 | 0.979 | **0.750** | 약 13분 |
| YOLO26s | 27 | 12 | **0.973** | 0.930 | 0.981 | 0.707 | 약 10분 |

- 표의 값은 모두 best epoch 기준이다.
- 학습 시간은 `results.csv`에 기록된 학습 시간이다.

### val mAP50-95 곡선 비교

![세 버전 학습 곡선](images/6-4/fig8_training_compare.png)

- **세 버전 모두 val 점수가 epoch마다 크게 오르내렸다.** 10 epoch 이후에도 mAP50-95가 0.1~0.3에서 0.7대까지 움직였다. 6-3 문서에서 YOLO11s에서만 확인했던 현상이 버전과 상관없이 나타난다.
- 조기 종료는 "best 이후 15 epoch 동안 더 좋아지지 않으면 멈춤"이다. 점수가 이렇게 흔들리면 **우연히 높게 나온 epoch가 best로 뽑히고, 그 뒤 15 epoch 안에 그 점수를 다시 넘지 못해 멈출 수 있다.**
- YOLO26s는 12 epoch의 높은 점수(0.707) 뒤에 27 epoch에서 멈췄다. 세 버전 중 가장 짧게 학습됐고, **충분히 학습되기 전에 멈췄을 가능성**이 있다. 이건 기록을 보고 한 추정이고 확인한 사실은 아니다.
- 흔들림의 원인으로 생각해 볼 수 있는 것도 6-3과 같다(추정).
  - val이 150장뿐이라 몇 장의 결과에도 점수가 크게 움직인다.
  - 학습률이 100 epoch에 맞춰 줄어들도록 되어 있는데, 일찍 멈춰서 학습률이 아직 높은 상태였다.

### 버전별 학습 곡선

YOLOv8s:

![YOLOv8s 학습 곡선](images/6-4/fig7_yolov8s_training.png)

YOLO11s:

![YOLO11s 학습 곡선](images/6-4/fig7_yolo11s_training.png)

YOLO26s:

![YOLO26s 학습 곡선](images/6-4/fig7_yolo26s_training.png)

### Ultralytics 원본 그림

학습이 끝날 때 Ultralytics가 val 150장으로 자동으로 만든 그림이다. YOLO26s 그림은 팀원에게 받았다.

| | YOLOv8s | YOLO11s | YOLO26s |
|---|---|---|---|
| 전체 학습 기록 | ![v8s results](images/6-4/yolov8s_results.png) | ![11s results](images/6-4/yolo11s_results.png) | ![26s results](images/6-4/yolo26s_results.png) |
| 혼동행렬 (정규화, val) | ![v8s confusion](images/6-4/yolov8s_confusion_matrix_normalized.png) | ![11s confusion](images/6-4/yolo11s_confusion_matrix_normalized.png) | ![26s confusion](images/6-4/yolo26s_confusion_matrix_normalized.png) |
| PR 곡선 (val) | ![v8s PR](images/6-4/yolov8s_BoxPR_curve.png) | ![11s PR](images/6-4/yolo11s_BoxPR_curve.png) | ![26s PR](images/6-4/yolo26s_BoxPR_curve.png) |

**혼동행렬에서 읽을 수 있는 것** (세로가 예측, 가로가 정답):

- **결함끼리 헷갈리는 경우는 거의 없다.** 세 버전 모두 대각선이 0.96~1.00이다. 다른 결함으로 잘못 분류한 비율은 칸마다 0.02 이하다.
- **오류는 대부분 "배경"과의 혼동이다.**
  - 맨 아래 background 행(결함을 놓친 비율)은 0.02 이하로 작다.
  - 맨 오른쪽 background 열은 결함이 없는 곳에서 잘못 잡은 박스가 어느 결함으로 나왔는지를 보여 준다. 여기서 short(0.16~0.29), mousebite(0.16~0.36), spur(0.13~0.29)의 비중이 크다. 4절에서 short가 가장 약했던 것과 같은 방향이다.
- 이 그림은 **val 150장**에서, Ultralytics 자체 기준값으로 만든 것이다. 그래서 val에서 고른 confidence 기준으로 test 499장을 평가한 2~4절 숫자와는 직접 맞지 않는다. YOLO26s가 test에서 open을 많이 놓친 것(4절)도 이 val 혼동행렬에서는 open 0.96으로 크게 드러나지 않는다.

## 8. 정리와 다음 단계

- **최종 모델 후보는 YOLO11s다.** YOLOv8s와 정확도는 같지만, 결함을 덜 놓치고 박스 위치도 조금 더 정확하다(IoU 0.5 F1 0.932). 6-3에서 이미 RF, RF-DETR과 비교한 모델이라는 점도 있다. 다만 YOLOv8s를 골라도 성능 차이는 거의 없다.
- **YOLO26s를 공정하게 평가하려면** patience를 30 정도로 늘리거나 고정 epoch 수(예: 50)로 세 버전을 다시 학습해 볼 수 있다. 조기 종료의 영향을 줄이는 방법이다. 단, 이렇게 하면 6-3 비교와 조건이 달라지므로 팀원과 먼저 정해야 한다.
- **short(붙음) 결함 보강:** 모든 모델에서 가장 약하다. `report.html`의 오류 예시로 원인을 먼저 확인한다.
