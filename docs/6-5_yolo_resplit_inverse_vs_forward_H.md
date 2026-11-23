# YOLO11s 재분할 실험: 역방향 H(warped_inverse_H) vs 정방향 H(aligned_H)

작성일 2026-11-23. 같은 재분할 데이터를 두 가지 방식으로 YOLO11s에 학습해 비교한다.

- **역방향 H (`warped_inverse_H`)**: 틀어진 영상을 그대로 입력하고, 정답 상자는 AKAZE H의 역행렬로 틀어진 좌표에 옮긴다.
- **정방향 H (`aligned_H`)**: 틀어진 영상을 AKAZE H로 정자세로 되돌린 정합 영상을 입력하고, 정답 상자도 정합 좌표로 맞춘다.

> 이 문서의 점수는 공식 split 결과(test 499장, YOLO11s F1 0.933, [6-3](6-3_detector_comparison_results_test499.md))와 **직접 비교하지 않는다.** 데이터 분할과 라벨 생성 방식이 다르다(1.3절).

---

## 1. 실험 조건

### 1.1 H의 방향

3-2 AKAZE 정합이 추정한 H의 방향은 `warped_to_reference`(틀어진 영상 → temp 좌표)이다. 이 방향을 정방향으로 부른다.

```
              AKAZE H (정방향, warped → temp)
 틀어진 영상  ────────────────────────────▶  정합 영상 (temp 좌표, 정자세)
 (warped)    ◀────────────────────────────
              H⁻¹ (역방향, temp → warped)
```

원본 정답 상자는 temp 좌표에 있다. 두 데이터셋은 이 상자를 다음처럼 만든다([1_prepare.py](../tools/yolo_resplit_experiment/1_prepare.py) `label_boxes`).

| | 입력 영상 | 정답 상자 | manifest `label_source` |
|---|---|---|---|
| warped_inverse_H | 틀어진 영상 그대로 | 원본 상자 → H⁻¹ → 화면 밖 부분 자름 → 다시 수평 상자로 감쌈 | `estimated_alignment_inverse` |
| aligned_H | 틀어진 영상에 H 적용 (흰색 채움) | 원본 상자 → H⁻¹ → 화면 밖 부분 자름 → H로 되돌림 | `estimated_alignment_roundtrip` |

warped_inverse_H 상자는 회전된 사각형을 감싼 상자라서 실제 결함보다 조금 크다. aligned_H 상자는 화면 밖으로 잘린 가장자리 상자를 빼면 원본 정답과 거의 같다.

### 1.2 데이터

| 항목 | 값 |
|---|---|
| 틀어진 영상 | `dataset/warped_persp0`, 회전 ±15°만 (크기·이동·원근 없음), 1,495장 |
| 분할 | 기판 그룹별 70/15/15, seed 42 → train 1,045 / val 226 / test 224 |
| 정합 H | `registration_ratio080_rotation15_20261120_143234_550933` (자동 + 수동 보정 103장) |
| 데이터셋 | `dataset/DeepPCB-resplit/{warped_inverse_H, aligned_H}` |
| dataset_hash | warped_inverse_H `d29b1b500ce7…`, aligned_H `b592f54c3ef6…` |

삭제한 4장(20085159, 20085167, 20085168, 77000053)은 흰 바탕 99.7% 이상이라 정합 H가 없던 영상이다.

### 1.3 공식 split과 다른 점

- **처음 보는 기판이 없다.** 모든 기판 그룹이 train·val·test에 골고루 들어간다. 공식 split은 test의 66%가 학습에 없는 기판이다.
- **라벨이 AKAZE H로 만들어졌다.** 정합 오차만큼 정답 상자도 어긋난다. 점수는 "AKAZE H로 옮긴 라벨과의 일치도"이다.
- 공식 test 이미지 일부가 새 train에 들어간다.

### 1.4 학습 설정 (두 데이터셋 같음)

YOLO11s(COCO 사전학습), 640px, batch 16, seed 42, 최대 100 epoch, Colab T4, Ultralytics 8.4.216.
`--stable` 옵션([6-4_train_yolo.py](../tools/6-4_train_yolo.py) `STABLE_CONFIG`):

| 설정 | 값 | 목적 |
|---|---|---|
| optimizer · lr0 | AdamW · 0.001 | auto와 같은 학습률을 명시 (auto는 lr0를 무시함) |
| cos_lr | True | 끝으로 갈수록 학습률을 부드럽게 줄임 |
| patience | 40 | 한 번 튄 epoch 뒤 바로 멈추지 않음 |
| close_mosaic | 15 | 마지막 15 epoch는 모자이크 없이 학습 |
| hsv_h · hsv_s · flipud | 0 · 0 · 0.5 | 흑백 영상이라 색 변형 끔, 위아래 뒤집기 추가 |

### 1.5 평가 방법

- 채점은 6-3과 같다. IoU 0.3 이상이고 결함 종류까지 맞아야 정답이다.
- confidence 임계값은 val에서 F1이 가장 높은 값을 고르고 test에 그대로 적용한다.
- 후처리 필터([tools/diff_filter_experiment](../tools/diff_filter_experiment/README.md)): YOLO 상자 안이 temp와 거의 같으면 지운다. temp는 **자동** AKAZE H로만 맞추며, 설정은 val에서만 고른다.

---

## 2. 역방향 H (warped_inverse_H) 결과

### 2.1 학습 경과

| 항목 | 값 |
|---|---|
| 진행 | 85 epoch에서 조기 종료 (best 45 + patience 40) |
| best epoch | 45 |
| val (Ultralytics) | precision 0.967, recall 0.941, mAP50 0.982, mAP50-95 0.663 |

- mAP50은 50 epoch 이후 0.94~0.99로 안정적이다. mAP50-95는 41 epoch 이후에도 0.34~0.66 사이를 오갔다(61~80 epoch 표준편차 0.051).
- best로 뽑힌 45 epoch(0.663)는 앞뒤(0.517, 0.561)보다 튄 값이다.
- 85 epoch에서 멈춰 `close_mosaic`(86 epoch부터)은 적용되지 않았다.
- **해석**: 결함 위치는 안정적으로 찾지만, 상자를 얼마나 딱 맞게 그리는지가 흔들린다. 감싼 상자라 상자 크기의 기준이 느슨한 것이 원인으로 추정된다(3.1절에서 확인).

### 2.2 test 성능 (224장)

| | 설정 (val에서 선택) | TP | FP | FN | F1 |
|---|---|---|---|---|---|
| 필터 없음 | confidence 0.6 | 1432 | 36 | 77 | **0.962** |
| 필터 적용 | confidence 0.5 + 차이 2px 이상, 허용 오차 2px | 1449 | 29 | 60 | **0.970** |

val에서도 같은 방향이었다(0.957 → 0.969).

| 결함 F1 | open | short | mousebite | spur | copper | pin-hole |
|---|---|---|---|---|---|---|
| 필터 없음 | 0.975 | **0.923** | 0.965 | 0.962 | 0.969 | 0.974 |
| 필터 적용 | 0.975 | 0.949 | 0.970 | 0.971 | 0.981 | 0.974 |

### 2.3 해석

- 가장 약한 결함은 **short**(미탐 25)이다. 비스듬한 평행 배선 사이에서 붙은 곳을 찾기 어렵다.
- 필터는 같은 임계값(0.5)에서 오탐 71 → 29로 42개를 지웠고, 진짜 결함은 4개만 잃었다. 오탐이 줄어 임계값을 0.6 → 0.5로 낮출 수 있었고, 그만큼 미탐이 77 → 60으로 줄었다.
- 필터를 건너뛴 영상은 자동 정합에 실패한 val·test 16장이다.

---

## 3. 정방향 H (aligned_H) 결과

### 3.1 학습 경과

| 항목 | 값 |
|---|---|
| 진행 | **100 epoch 완주** |
| best epoch | 76 |
| val (Ultralytics) | precision 0.985, recall 0.958, mAP50 0.988, mAP50-95 0.708 |

mAP50-95 흔들림을 같은 구간끼리 비교하면 다음과 같다.

| 구간 | warped_inverse_H (범위 · 표준편차) | aligned_H (범위 · 표준편차) |
|---|---|---|
| 41~60 epoch | 0.34~0.66 · 0.083 | 0.50~0.70 · 0.053 |
| 61~80 epoch | 0.43~0.63 · 0.051 | 0.57~0.71 · 0.036 |
| 81 epoch 이후 | 5 epoch만 진행 | 0.63~0.67 · **0.015** |

- 같은 구간에서 흔들림이 30~40% 작다. 상자가 원본에 가까운 라벨이라 위치 학습이 덜 흔들린 것으로 보인다(2.1절 추정과 맞음).
- 100 epoch까지 진행해 `close_mosaic` 구간(86~100)에 들어갔고, 이 구간이 가장 안정적이었다.
- best로 뽑힌 76 epoch(0.708)는 여전히 앞뒤(0.593, 0.608)보다 튄 값이다. **best 선택 문제는 남아 있다.**

### 3.2 test 성능 (224장)

| | 설정 (val에서 선택) | TP | FP | FN | F1 |
|---|---|---|---|---|---|
| 필터 없음 | confidence 0.6 | 1451 | 19 | 58 | **0.974** |
| 필터 적용 | confidence 0.5 + 차이 3px 이상, 허용 오차 2px | 1450 | 11 | 59 | **0.976** |

val: 0.974 → 0.975.

| 결함 F1 | open | short | mousebite | spur | copper | pin-hole |
|---|---|---|---|---|---|---|
| 필터 없음 | 0.985 | **0.961** | 0.975 | 0.975 | 0.971 | 0.974 |
| 필터 적용 | 0.983 | 0.961 | 0.977 | 0.981 | 0.981 | 0.974 |

### 3.3 해석

- 오탐이 처음부터 19개뿐이다. 정합 영상을 넣는 것만으로 "정상 영상과 비교하는" 효과를 상당 부분 얻는다.
- 그래서 필터 효과가 작다. 오탐 8개를 더 줄였지만 진짜 결함도 8개 지워 F1은 +0.002다.
- short가 0.961로 크게 좋아졌다. 그래도 여전히 가장 낮은 축에 속한다.

---

## 4. 두 결과 비교

### 4.1 한눈에 보기

| 항목 | 역방향 H (warped_inverse_H) | 정방향 H (aligned_H) |
|---|---|---|
| 입력 | 틀어진 영상 그대로 | AKAZE로 정합한 영상 |
| 학습 진행 | 85 epoch 조기 종료 | 100 epoch 완주 |
| val mAP50-95 (best) | 0.663 | 0.708 |
| val F1 (필터 없음) | 0.957 | **0.974** |
| test F1 (필터 없음) | 0.962 | **0.974** |
| test F1 (필터 적용) | 0.970 | **0.976** |
| test 오탐 / 미탐 (필터 없음) | 36 / 77 | **19 / 58** |
| short F1 (필터 없음) | 0.923 | **0.961** |
| 필터 효과 (test F1) | +0.008 | +0.002 |
| YOLO 1장 처리 | 11.8ms | 12.0ms |
| 검사 전에 정합 필요 | 아니요 | **예** (1장 약 76ms, 3-0 기록) |
| 정합 실패 영상 | 그대로 검사 가능 | 검사 불가 |

### 4.2 수동 보정 영향 확인

aligned_H 데이터셋의 test 15장은 수동 보정 H로 정렬했다. 실제 검사라면 정합 실패로 처리될 영상이다. 이 15장을 빼고 자동 정합된 test 209장만 비교해도 결론은 같다.

| test 209장 (자동 정합만) | F1 필터 없음 | F1 필터 적용 |
|---|---|---|
| warped_inverse_H | 0.962 | 0.970 |
| aligned_H | **0.974** | **0.976** |

aligned_H가 좋은 이유는 수동 보정이 아니라 정합 영상 입력에 있다.

### 4.3 해석

1. **정합 후 YOLO가 더 정확하다.**
   - test F1이 0.962 → 0.974로 올랐고, 오탐·미탐이 모두 줄었다.
   - 가장 약했던 short가 0.923 → 0.961로 가장 크게 좋아졌다.
2. **학습도 더 안정적이다.**
   - 라벨 상자가 원본에 가까워 mAP50-95 흔들림이 작다.
   - 끝까지 학습해 `close_mosaic` 구간까지 갔다.
3. **후처리 필터는 틀어진 영상 모델에서만 의미가 있다.**
   - 정합 영상 모델은 이미 오탐이 적어 필터가 지울 것이 거의 없다.
4. **대가는 시간과 정합 실패다.**
   - 검사 1장당 정합 시간(약 76ms)이 YOLO(약 12ms)보다 크다.
   - 정합에 실패한 영상은 aligned 모델로 검사할 수 없다.
5. **두 실험 모두 best epoch가 튄 값으로 뽑혔다.**
   - `--stable`은 흔들림을 줄였지만 best 선택 문제는 해결하지 못했다.

---

## 5. 최종 성능: 두 모델을 묶은 검사 시스템

모델은 두 개(각자의 `best.pt`)이므로 두 점수를 평균 내지 않는다. 실제 검사 흐름대로 영상마다 모델을 고르고, 결과를 같은 좌표로 채점해 점수 하나를 낸다.

```
틀어진 검사 영상
   ├─ 자동 AKAZE 정합 성공 ─▶ 정합 영상 → aligned_H 모델 → 상자를 H⁻¹로 틀어진 좌표에 되돌림
   └─ 자동 정합 실패 ──────▶ 틀어진 영상 → warped_inverse_H 모델 (예비)
→ 모든 상자를 틀어진 좌표의 같은 정답(warped_inverse_H 라벨)으로 채점
```

- 수동 보정이 필요했던 영상은 엄격하게 "자동 정합 실패"로 보고 예비 모델로 보냈다.
- 임계값은 두 모델 모두 val에서 고른 0.6이며, 필터는 쓰지 않았다.

| | 모델 배정 | TP | FP | FN | F1 |
|---|---|---|---|---|---|
| val 226장 | aligned 212 + 예비 14 | 1469 | 15 | 67 | 0.973 |
| **test 224장** | aligned 209 + 예비 15 | 1450 | 20 | 59 | **0.9735** |
| (참고) test, warped 모델만 | warped 224 | 1432 | 36 | 77 | 0.962 |

**보고 문장 예시**: 자동 AKAZE 정합에 성공한 영상은 정합 영상으로 학습한 YOLO11s로, 실패한 영상(test 15장, 6.7%)은 틀어진 영상으로 학습한 YOLO11s로 검사했다. 모든 결과를 틀어진 영상 좌표로 옮겨 같은 정답으로 채점한 결과, test 224장에서 F1 0.9735(TP 1450, FP 20, FN 59)였다. 임계값은 두 모델 모두 val에서 정했다.

위 시스템 점수는 일회성 계산 결과다. 재실행용 [2_evaluate_system.py](../tools/yolo_resplit_experiment/2_evaluate_system.py)를 추가했다. 저장된 두 모델의 `predictions.json`을 재사용하며 재학습·재추론하지 않는다. 아래 명령은 프로젝트 루트의 PowerShell에서 실행한다.

```powershell
python tools/yolo_resplit_experiment/2_evaluate_system.py `
  --dataset-root dataset/DeepPCB-resplit `
  --warped-predictions outputs/yolo_resplit_experiment/training/warped_inverse_H/predictions_20261123_102623_965336/predictions.json `
  --aligned-predictions outputs/yolo_resplit_experiment/training/aligned_H/predictions_20261123_113313_591377/predictions.json
```

- 두 manifest 자체의 해시·좌표계·ID·split 및 예측 파일과 공통 정합 기록을 검증한다. 저장된 예측만 평가하므로 이미지 파일은 다시 읽지 않는다.
- 라벨 LF/CRLF 차이는 원본을 바꾸지 않고 메모리에서 양쪽 해시를 계산한다. 라벨 줄바꿈만 바꾼 manifest가 학습 dataset_hash와 정확히 일치하고 기존 호환 검증도 통과할 때만 사용한다. 실패하면 `inputs.json`에 로컬/학습 해시를 저장하고 중단한다.
- 다른 위치에 보관한 학습 당시 manifest는 `--warped-manifest <warped_inverse_H/manifest.json> --aligned-manifest <aligned_H/manifest.json>`으로 지정한다. 정합 실행 폴더를 옮겼다면 `--alignment-root <registration 실행 폴더>`를 지정한다. 새 경로의 diagnosis.json도 원본 SHA256과 같아야 한다.
- 수동 보정은 무조건 예비 모델로 보낸다. 자동 기록은 `status=ok`이고 유효한 H일 때만 aligned 모델로 보낸다. 자동 정합 기록의 누락·변경은 점수가 조용히 바뀌지 않도록 오류로 중단한다. 따라서 manifest에 기록된 자동 `diagnosis.json`도 해당 경로에 필요하다.
- aligned 예측의 네 모서리를 H⁻¹로 옮겨 수평 외접 상자로 만들고 영상 경계로 자른다. 비교 기준은 warped 라벨이며 confidence는 두 모델 모두 0.6, 필터 없음으로 고정한다. test로 설정을 다시 선택하지 않는다.
- `outputs/yolo_resplit_experiment/system_날짜시간/`에 `summary.csv`(val/test, 시스템/warped 단독, IoU 0.3·0.5), `summary.json`(종류별 성능·배정 수·입력 해시), `routed_predictions.json`(모델 배정·변환 상자), `per_image.json`을 저장한다. YOLO 처리 실패도 제외하지 않고 FN으로 집계한다.
- 정합·추론을 다시 실행하지 않으므로 이 스크립트 실행 시간은 실제 검사 시스템의 처리 시간이 아니다. 기존 모델·GUI·원본 파일은 수정하지 않는다.

2026-11-23 학습 당시 manifest를 받아 실제 예측 파일로 재실행했다. warped는 Downloads의 `manifest (1).json`, aligned는 `manifest.json`이며 학습 dataset_hash와 정확히 일치했다. `--alignment-source manifest` 모드는 해시가 검증된 학습 manifest의 정합 방식과 H를 재사용한다. 원래 diagnosis.json이 다른 PC 경로에 있어도 오프라인으로 당시 시스템 배정을 재현할 수 있으며, 자동 정합 자체의 재실행·독립 검증을 뜻하지 않는다. `diagnosis` 기본 모드는 기존처럼 자동 진단 원본도 검증한다.

```powershell
python tools/yolo_resplit_experiment/2_evaluate_system.py `
  --warped-manifest "C:/Users/user/Downloads/manifest (1).json" `
  --aligned-manifest "C:/Users/user/Downloads/manifest.json" `
  --alignment-source manifest `
  --warped-predictions outputs/yolo_resplit_experiment/training/warped_inverse_H/predictions_20261123_102623_965336/predictions.json `
  --aligned-predictions outputs/yolo_resplit_experiment/training/aligned_H/predictions_20261123_113313_591377/predictions.json
```

결과: `outputs/yolo_resplit_experiment/system_20261123_122946_851811/`. val은 aligned 212 + 예비 14, TP 1469 / FP 15 / FN 67 / F1 0.972848, test는 aligned 209 + 예비 15, TP 1450 / FP 20 / FN 59 / F1 0.973481로 재현됐다. 기존 test F1 표기 0.974는 반올림 오류였으며 4자리 표기 0.9735로 정정했다.

2026-11-23 로컬 파일 조사: 예측 파일 해시는 warped `d29b1b50…`, aligned `b592f54c…`이나 현재 로컬 manifest는 각각 `7ded6ac4…`, `9866548d…`다. 라벨 1,495개를 모두 LF 또는 CRLF로 계산해도 학습 해시가 재현되지 않았다. 따라서 현재 파일 조합은 단순 줄바꿈 호환만으로 평가할 수 없으며, 학습 당시 manifest와 정합 기록을 확인해야 한다. 해시 검사를 해제하거나 원본 manifest의 해시만 덮어쓰지 않는다.

---

## 6. 한계와 다음 단계

### 샘플 이미지 확인

프로젝트 루트에서 다음 명령을 실행하면 최신 완료 시스템 평가의 test 샘플을 단일 HTML로 저장한다.

```powershell
python tools/yolo_resplit_experiment/3_sample_gallery.py
```

생성된 `outputs/yolo_resplit_experiment/gallery_날짜시간/gallery.html`을 브라우저에서 연다. 이미지가 HTML 안에 포함되어 서버 없이 파일 하나로 공유할 수 있다. 화면은 ① 틀어진 원본의 정답, ② 정합 영상의 정답·aligned 예측, ③ 틀어진 좌표의 정답·최종 예측 순서다. 초록은 정답, 빨강은 예측이며 confidence도 표시한다. 예비 경로는 ② 대신 예비 사용 안내를 표시한다.

오류가 많은 20장, 예비 모델 전체, short 포함 10장, 정상 검출 5장을 중복 없이 고른다. 보기 필터와 ID 검색이 가능하며 무작위 성능 표본은 아니다. `--split val`로 val을, `--system-run <평가 폴더>`로 특정 실행을 지정할 수 있다. 학습 당시 manifest·aligned 예측 경로는 평가 summary에서 읽는다.

이미지는 학습 manifest의 SHA256과 일치해야 표시한다. 로컬 정합 이미지가 다르면 검증된 틀어진 원본과 학습 H로 메모리에서 재생성하고, 재생성 PNG도 학습 해시와 일치할 때만 표시한다. 원본 데이터·모델·GUI는 변경하지 않는다.

실제 생성 결과: `outputs/yolo_resplit_experiment/gallery_20261123_123922_124600/gallery.html` (test 44개 샘플).

**한계**
- 처음 보는 기판이 없는 split이다. 공식 split에서 오탐의 주원인이었던 "처음 보는 기판의 정상 구멍"은 시험하지 못했다(이번 pin-hole 오탐 0~2개).
- 라벨이 AKAZE H 기반이라 정합 오차가 정답에 섞인다.
- 두 데이터셋의 정답 상자 모양이 조금 다르다(감싼 상자 vs 원본에 가까운 상자). IoU 0.3 기준에서는 영향이 작다.
- test 224장, 학습 1회(seed 42)라 차이의 통계적 신뢰도는 확인하지 않았다.

**다음 단계**
1. best 선택 방식 비교: best vs 마지막 epoch, 또는 mAP50 중심 기준. `last.pt` 검출이 필요하다.
2. 공식 split(처음 보는 기판 포함)에서 정합 영상 모델과 후처리 필터의 효과 확인.
3. 추가한 5절 재실행 스크립트로 실제 결과를 재현하고 시스템 처리 시간은 별도로 측정.

---

## 7. 재현 방법과 결과 위치

```powershell
# 데이터 생성 (이미 실행됨, 2026-11-20 17:46)
python tools/yolo_resplit_experiment/1_prepare.py --source dataset/warped_persp0 --alignment outputs/akaze_inspection/registration_ratio080_rotation15_20261120_143234_550933
# 학습·검출: tools/6-4_yolo_colab.ipynb (VARIANT만 바꿔 두 번 실행, --stable)
# 후처리 필터
python tools/diff_filter_experiment/1_diff_filter.py --dataset dataset/DeepPCB-resplit/warped_inverse_H --predictions outputs/yolo_resplit_experiment/training/warped_inverse_H/predictions_20261123_102623_965336/predictions.json
python tools/diff_filter_experiment/1_diff_filter.py --dataset dataset/DeepPCB-resplit/aligned_H --predictions outputs/yolo_resplit_experiment/training/aligned_H/predictions_20261123_113313_591377/predictions.json
```

| 결과 | 위치 |
|---|---|
| warped_inverse_H 학습 | `outputs/yolo_resplit_experiment/training/warped_inverse_H/yolo_20261123_095135_135143/` |
| warped_inverse_H 검출 | `.../warped_inverse_H/predictions_20261123_102623_965336/` |
| aligned_H 학습 | `outputs/yolo_resplit_experiment/training/aligned_H/yolo_20261123_104353_689723/` |
| aligned_H 검출 | `.../aligned_H/predictions_20261123_113313_591377/` |
| 필터 결과 | `outputs/diff_filter_experiment/filter_20261123_103857_785313/` (warped), `filter_20261123_113808_247983/` (aligned) |
