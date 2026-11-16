# AKAZE 정합·결함 후보 추출 결과와 개선 과제

작성일은 2026-11-13이다. 저장된 평가 JSON·설정과 현재 코드를 확인한 시점의 결과를 정리했다.

## 1. 처리 구성

| 파일 | 역할 |
|---|---|
| `tools/3-1_akaze_best.py` | trainval 1,000장의 8개 매칭·검증 조합을 비교하고 최우수 설정 저장 |
| `tools/3-3_akaze_registration.py` | 저장된 조합으로 전체 정합 후 칸별 ECC 미세 보정 |
| `tools/3-3_akaze_review_ui.py` | 정합 실패·review 영상을 확인하고 수동 판정 저장 |
| `tools/3-4_akaze_defect_candidates.py` | 결함 후보·BBox·Contour 추출과 평가 |
| `tools/3-4_akaze_roi_classifier.py` | trainval 후보 ROI로 Random Forest 분류기 학습, 후보별 결함 종류 예측 |
| `tools/3-4_akaze_defect_review_ui.py` | 정답·후보 BBox, 정합 overlay, 차영상·마스크 확인 |

조합 선택에는 trainval을 사용한다. 최종 성능은 `--split test`로 시험셋을 지정해 평가한다. 정합과 결함 추출을 분리했으므로, 추출 설정을 조정할 때 저장된 정합 결과를 재사용할 수 있다.

## 2. 현재 정합 설정

`outputs/akaze_inspection/comparison/best.json`에 기록된 최우수 조합은 `bidirectional_ratio`이다.

| 항목 | 설정 |
|---|---|
| 정합 입력 | `dataset/warped_persp0`의 틀어진 test와 원본 temp |
| 조합 선택 대상 | trainval 1,000장 |
| 특징점 | AKAZE, 최대 3,000개, 검출 임계값 0.001 |
| 특징점 매칭 | BFMatcher, Hamming 거리, 영상 전체에서 최근접 후보 2개 비교 |
| 매칭 필터 | 양방향 ratio 0.75, 동일 참조점 중복 제거 |
| Cross-check / 왕복 검증 | 선택된 조합에서 둘 다 끔 |
| 전체 변환 | RANSAC 유사 변환, 임계값 3px |
| 미세 정합 | ECC 4×4, 칸별 평행이동 최대 5px |
| 최종 영상 | 칸별 이동량을 선형 보간하고 remap 적용 |

`aligned_global.png`는 전체 변환 적용 결과이며, `aligned.png`는 ECC를 포함한 최종 결과다. `valid_mask.png`는 최종 영상에서 비교 가능한 영역이다. H에는 전체 변환을, 진단 JSON의 `local`에는 ECC 이동량을 기록한다.

원본 test에서 밝기 128 이상인 픽셀 비율이 99.7%를 초과하면 최종 상태를 강제 `ok`로 처리한다. 원래 정합 판정은 `alignment_status`에 남긴다. 강제 `ok` 영상도 결함 검사에 포함하며, 원래 정합이 불량하면 원본 test와 temp를 비교한다.

## 3. 현재 결함 추출 설정

분류기 추가 전 test 실행의 `summary.json`에 기록된 설정이다. 이후 코드 변경은 9장에 정리했다.

| 항목 | 값 |
|---|---|
| 검사 대상 | `test.txt`에 있는 이미지 |
| 차영상 | `absdiff(temp, 검사 영상)` |
| 이진화 임계값 | 127 초과 |
| 첫 열림 연산 | 3×3 |
| 경계 제거 | 템플릿 밝기 128 미만 배선의 경계 띠 1px 제거 |
| 추가 열림 연산 | 경계 제거 후 3×3 한 번 더 적용 |
| 유효 영역 경계 제외 | 3px |
| 가까운 조각 병합 | 간격 4px |
| 최소 후보 면적 | 실제 마스크 픽셀 20개 이상 |
| BBox padding | 사방 8px, 영상 경계로 제한 |
| NMS | 후보끼리 IoU 0.5 초과 시 검출 면적이 큰 후보 우선 |
| 정답 매칭 | IoU 0.3 이상, IoU 내림차순 1:1 매칭 |
| 평가 범위 | 결함 종류를 구분하지 않는 위치 검출 평가 |

마스크의 팽창은 가까운 조각을 묶는 데 사용한다. 면적과 윤곽선은 팽창 전 검출 픽셀로 계산한다.

정합 GUI의 수동 판정은 해당 정합 폴더의 `manual_reviews.csv`에 저장된다. 추출 단계는 이 파일의 `정합 양호` 판정을 승인으로 반영한다. 유효한 입력이 있는 자동 `ok`, 수동 승인, 흰색 강제 `ok` 영상을 처리하며 보류·입력 오류 영상은 평가 제외 목록에 기록한다.

## 4. 분류기 추가 전 test 결과

결과 파일은 `outputs/akaze_inspection/defects_test/evaluation.json`과 `summary.json`이다.

| 항목 | 결과 |
|---|---:|
| test 입력 | 500장 |
| 평가 포함 | 479장 |
| 평가 제외 | 21장 |
| 평가 대상 정답 결함 | 3,020개 |
| 후보 수 | 3,188개 |
| TP | 2,872 |
| FP | 316 |
| FN | 148 |
| Precision | 90.09% |
| Recall | 95.10% |
| F1 | 92.53% |

합산 TP·FP·FN으로 계산한 micro 지표다. 제외한 21장의 정답 결함은 이 지표의 FN에 포함하지 않는다.

### 결함 종류별 Recall

평가에 포함된 test 479장의 정답 라벨과 `evaluation.json`의 `matches[].gt_index`를 대조해 집계했다. 종류별 Recall은 해당 종류의 정답 결함 중 후보와 위치가 매칭된 비율이다. 후보의 결함 종류를 예측하는 분류 정확도는 평가하지 않는다.

| 결함 종류 | 정답 수 | 찾음(TP) | 놓침(FN) | Recall |
|---|---:|---:|---:|---:|
| open (단선) | 641 | 590 | 51 | 92.04% |
| short (합선) | 472 | 447 | 25 | 94.70% |
| mousebite (마우스바이트) | 558 | 508 | 50 | 91.04% |
| spur (돌기) | 459 | 449 | 10 | 97.82% |
| copper (잔동) | 441 | 438 | 3 | 99.32% |
| pin-hole (핀홀) | 449 | 440 | 9 | 98.00% |
| **전체** | **3,020** | **2,872** | **148** | **95.10%** |

놓친 결함은 open 51개와 mousebite 50개로, 전체 FN 148개 중 101개(68.24%)가 두 종류에 해당한다. 작은 단선 개선 실험에서는 open의 FN 51개를 기준으로 추적한다. 이 집계만으로 면적 필터가 각 누락의 원인이라고 확정할 수는 없다.

정합 자동 판정은 통과 445장, review 40장, 실패 15장이었다. 최신 추출 결과에는 자동 통과 445장과 수동 승인 34장이 포함됐다. 수동 승인 중 원래 review는 33장, 원래 failed는 1장이다. `manual_reviews.csv`에는 정합 양호 34건과 정합 불량 20건이 기록돼 있다.

다른 범위의 저장 결과도 구분해서 볼 필요가 있다.

| 결과 | 평가 포함 / 제외 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 현재 전체 범위 `defects/evaluation.json` | 1,258 / 242장 | 92.56% | 95.32% | 93.92% |
| 현재 test 범위 `defects_test/evaluation.json` | 479 / 21장 | 90.09% | 95.10% | 92.53% |
| 기존 문서 최종 결과, 정합 통과 test | 478 / 22장 | 91.57% | 95.00% | 93.25% |

전체 범위 결과에는 trainval이 포함된다. 기존 문서는 원본 test에 위치 제한 매칭을 적용한 결과이고, 현재는 틀어진 입력과 양방향 ratio 매칭을 사용한다. 평가 대상 ID와 수동 승인 여부도 달라 위 수치를 설정 하나의 개선 효과로 해석할 수 없다. 기존 문서의 최신 결과는 [2-4_test500_final_evaluation.md의 9장](2-4_test500_final_evaluation.md#9-최종-결과-정합-통과-쌍-기준)에 있다.

## 5. 진행하면서 반영한 변경

- 정합 비교·정합 수행·결함 추출을 각각 실행할 수 있도록 분리했다.
- 최우수 조합 선택을 trainval 1,000장으로 제한하고 저장된 설정을 재사용하도록 했다.
- 정합 후 ECC 미세 보정과 최종 유효 마스크를 결함 추출에 연결했다.
- 후보 BBox padding, 가까운 조각 병합, NMS를 추가했다.
- 주변 밝기 허용 방식에서 템플릿 경계 1px 제거와 추가 열림 연산으로 변경했다.
- test 전용 실행, 수동 승인 반영, 흰색 강제 `ok` 영상의 추출을 지원했다.
- GUI에 정답·후보 BBox, 최대 IoU 표시, 정합 overlay와 차영상·마스크 모드를 추가했다.

## 6. 관찰한 문제

### 6.1 배선 외곽의 정합 잔차가 결함 후보로 남음

사용자 GUI 확인에서 배선 외곽이 살짝 어긋나거나 비틀린 영역이 후보로 잡혔다. 현재 칸별 ECC는 평행이동을 추정하므로, 칸 내부의 회전·부분 변형이나 배선 굵기 차이가 남을 수 있다. 개별 영상에서 이 중 어떤 원인이 지배적인지는 추가 확인이 필요하다.

### 6.2 마스크에 남은 작은 단선이 BBox로 채택되지 않음

사용자는 얇은 배선이 끊어진 작은 결함이 `mask.png`에는 남지만 후보로 잘 잡히지 않는 현상을 확인했다. 개별 ID, 후보 픽셀 수와 탈락 단계는 아직 기록하지 않았다.

현재 코드에서 후보가 만들어지는 순서는 다음과 같다.

```text
최종 mask → 가까운 조각 묶기 → 실제 검출 면적 계산
          → 20픽셀 미만 제거 → BBox 생성·padding → NMS → IoU 평가
```

따라서 마스크에 남은 작은 단선은 최소 면적 필터의 영향을 먼저 확인해야 한다. padding은 면적 필터 뒤에 적용되므로 면적 부족으로 탈락한 결함을 복원하지 못한다. 조각 병합으로 실제 검출 면적의 합이 커질 수 있지만, 팽창으로 채운 빈 픽셀은 면적에 포함하지 않는다.

면적 조건을 통과했어도 NMS에서 제거되거나, 주변 후보와 병합돼 BBox가 정답과 달라질 수 있다. BBox가 생성됐지만 IoU가 0.3 미만이면 FP와 FN으로 집계될 수 있다. 이 경우와 BBox 자체가 생성되지 않은 경우를 구분해서 확인한다.

## 7. 개선 과제와 확인 방법

| 우선순위 | 개선 과제 | 확인할 내용 |
|---|---|---|
| 1 | 작은 단선의 탈락 단계 기록 | 실제 검출 면적, 병합 여부, NMS 제거 여부, 정답과의 IoU를 후보별로 확인 |
| 2 | 최소 면적 20 → 10 → 5px 비교 | 작은 단선 Recall 증가와 경계 잔차 FP 증가를 함께 측정 |
| 3 | 면적 외 형상·연결성 조건 검토 | 작은 후보 주변에서 정상 배선과 비교해 연결이 끊겼는지 확인하는 보조 조건 검토 |
| 4 | 병합·NMS 영향 분리 | 병합을 끄거나 NMS를 끈 실험으로 인접 단선이 합쳐지거나 제거되는지 확인 |
| 5 | 열림·경계 제거 영향 확인 | 마스크에서 이미 사라진 결함은 열림 크기와 경계 제외 폭을 따로 비교 |
| 6 | 정합 잔차 개선 | ECC 칸 수와 보정 모델을 trainval에서 비교하고 실제 결함이 보존되는지 확인 |

사용자가 현재 확인한 현상은 최종 마스크에 픽셀이 남은 경우이므로, 우선 면적 필터와 이후 후보 처리부터 조사한다. 작은 단선 개선은 결함 종류 `open`의 Recall을 별도로 집계해 확인한다.

설정 선택에는 trainval을 사용한다. 동일 입력·승인 목록·평가 기준에서 한 설정씩 비교하고 Precision·Recall·F1, FP, open의 FN을 기록한다. test는 설정을 확정한 뒤 최종 평가에 사용한다.

## 8. 파일별 확인 용도

| 파일 | 확인할 내용 |
|---|---|
| 정합 `aligned_global.png` / `aligned.png` | ECC 전후 정합 상태 |
| 정합 `overlay.png` | 템플릿과 정합 영상의 경계 겹침 |
| 정합 `manual_reviews.csv` | 수동 승인·불량 판단 |
| 추출 `diff.png` | 템플릿과 검사 영상의 밝기 차이 |
| 추출 `mask.png` | 열림·경계 제거 이후의 후보 픽셀, 면적 필터·NMS 적용 전 |
| 추출 `overlay.png` | 최종 후보 BBox와 윤곽선 |
| 추출 `candidates.json` | 최종 후보 BBox, 실제 검출 면적, 중심점, 윤곽선 |
| 추출 `evaluation.json` | TP·FP·FN, 매칭 IoU, 이미지별 지표와 제외 목록 |
| 추출 `summary.json` | 처리·보류 목록, 사용한 입력 경로와 실행 설정 |

이번 정리에서는 저장된 결과와 코드를 읽었다. 개선 실험과 재평가는 수행하지 않았다. 얇은 배선 단선의 구체적인 탈락 원인은 개별 사례의 면적·후보 처리 기록으로 확인해야 한다.

## 9. 후보별 분류와 결과 저장 추가 변경

### 9.1 후보 BBox별 결함 종류 예측

한 이미지에 여러 결함이 있으므로 이미지 전체에 하나의 종류를 부여하지 않고, 추출한 후보 BBox마다 종류를 예측한다. `tools/3-4_akaze_roi_classifier.py`의 OpenCV Random Forest(`RTrees`)를 사용한다.

- 입력 특징: 후보 영역의 템플릿·검사 영상·부호 있는 차이를 각각 32×32로 변환하고, 상대 BBox 크기와 밝기 변화 비율을 추가한다.
- 결함 종류: `open`(단선), `short`(합선), `mousebite`(마우스바이트), `spur`(돌기), `copper`(잔동), `pin-hole`(핀홀).
- 추가 학습 종류: `background`(배경, class_id 0). 후보와 모든 정답 BBox가 전혀 겹치지 않으면 배경 학습 표본으로 사용한다.
- 학습은 `trainval.txt`에 속하는 후보만 사용한다. 정답과 IoU 0.3 이상으로 매칭되는 종류가 하나이면 해당 종류를 사용하고, 약한 겹침이나 여러 종류가 섞인 모호한 후보는 학습에서 제외한다.
- 정답 라벨은 학습·평가에 사용하며, 검사 시 종류 예측에는 사용하지 않는다.

`--classifier`를 생략해도 프로젝트 루트의 `outputs/akaze_inspection/classifier/model.yml`을 기본으로 불러온다. 모델이 없으면 오류로 종료하며 자동 학습하거나 분류를 생략하지 않는다. 다른 모델은 `--classifier 모델경로`로 지정한다. 최초 학습용 후보를 만들거나 분류 없이 비교하려면 `--no-classifier`를 지정한다.

### 9.2 background 후보의 최종 BBox 제외

종류 예측 후 `class_id == 0`인 후보는 최종 후보 목록에서 제거하고 나머지 후보 번호를 다시 매긴다. 이 목록으로 `overlay.png`, `candidates.json`, `candidates.csv`, 후보 수와 평가를 저장한다. GUI에서도 저장된 최종 목록을 사용하므로 background BBox가 표시되지 않는다. 기존 결과에 적용하려면 추출을 다시 실행해야 한다.

`diff.png`와 `mask.png`는 분류 전 차영상·마스크이므로 background로 제거된 영역의 픽셀이 남을 수 있다. 분류기가 실제 결함을 background로 오판하면 그 BBox도 제거되어 FN이 늘고 Recall이 낮아질 수 있다. `--no-classifier` 실행에는 이 제거가 적용되지 않는다.

### 9.3 평가와 GUI 표시

기존 위치 기준 Precision·Recall·F1을 유지하고, 분류기를 사용한 결과에는 위치와 예측 종류가 모두 맞아야 TP가 되는 종류별 평가를 추가한다. `evaluation.json`의 `classification`에 합산 지표·종류별 지표·혼동 행렬을, `evaluation.csv`에는 `class_tp`, `class_fp`, `class_fn`, `class_precision`, `class_recall`, `class_f1`을 저장한다. 혼동 행렬은 위치가 매칭된 쌍만 집계하므로 전체 누락·오탐은 TP·FP·FN도 함께 확인한다.

GUI 오른쪽의 **후보별 예측 종류**를 **확인할 항목** 위에 배치하고 영문 종류와 한글 이름을 함께 표시한다. 위치 기준으로 정답과 매칭된 후보의 예측 종류가 다르면 해당 항목을 빨간 글씨로 표시하고 정답 종류를 덧붙인다. 정답과 매칭되지 않은 후보는 종류 정오를 단정해 빨갛게 표시하지 않는다. W/S 이미지 이동과 A/D 비교 모드 이동은 유지한다.

4장의 지표와 종류별 Recall은 분류기 추가 전 위치 검출 결과다. background 제거 후 성능이나 종류 분류 성능을 나타내지 않으며, 변경 후 재평가 수치는 이번 문서에 추가하지 않았다.

### 9.4 같은 출력 경로로 재실행

아래 덮어쓰기 설명은 2026-11-13 시점의 기록이다. 2026-11-16부터 정합·결함 추출은 실행 날짜·시간별 폴더에 저장한다. 현재 파일명과 실행 순서는 [Streamlit 사용 안내의 실행별 저장](5-1_streamlit_dashboard.md#정합결함-추출의-실행별-저장)에 정리했다.

3-2·3-3·3-4는 같은 명령어를 다시 실행하면 같은 출력 경로에 결과를 덮어쓴다. `--out`은 결과를 다른 곳에 보관하려는 경우에 지정한다.

| 실행 파일 | 기본 출력 | 재실행 동작 |
|---|---|---|
| `3-2_akaze_failure_compare.py` | `outputs/akaze_failure_compare.csv` | 비교 CSV 갱신 |
| `3-3_akaze_registration.py` | `outputs/akaze_inspection/registration` | 상태별 CSV·summary JSON·샘플별 진단 JSON과 PNG 갱신 |
| `3-4_akaze_defect_candidates.py` | `outputs/akaze_inspection/defects` | 후보 CSV·평가 CSV/JSON·summary JSON·샘플별 후보 JSON과 PNG 갱신 |

3-3은 입력 목록과 검출기를 준비한 뒤 기존 `ok`·`failed`·`review` 하위 샘플의 생성 파일을 정리한다. 상태가 달라지거나 실행 대상이 줄어도 과거 진단이 다음 추출에 섞이지 않는다. `manual_reviews.csv`는 유지하므로 정합 설정을 바꾸었다면 기존 수동 판정도 GUI에서 다시 확인한다.

3-4는 입력 목록·모델·수동 판정을 읽은 뒤 기존 샘플의 `diff.png`, `mask.png`, `overlay.png`, `candidates.json`을 정리한다. 이번에 제외된 이미지의 과거 결과도 정리한다. 빈 샘플 폴더와 별도 메모 파일은 유지한다.

생성 파일 정리 후 중단되면 결과가 일부만 남을 수 있다. 같은 명령어를 끝까지 다시 실행한다. 같은 출력 폴더를 쓰는 작업은 한 번에 하나씩 실행한다. 분류기 학습의 기존 모델 경로 보호는 유지한다.

### 9.5 실행 순서

프로젝트 최상위 `PCB_AOI` 폴더의 PowerShell에서 아래 순서로 실행한다. 원본 데이터, `trainval.txt`·`test.txt`, `dataset/warped_persp0`의 images·labels가 준비되어 있어야 한다.

```powershell
conda activate pcb
```

1. trainval로 정합 조합을 선택한다. `outputs/akaze_inspection/comparison/best.json`이 준비되어 있으면 다음 단계로 진행한다. 3-1 스크립트는 기존 비교 폴더가 있으면 중단하므로 재선정 시 별도 `--out`을 지정한다.

```powershell
python tools/3-1_akaze_best.py
```

2. 필요하면 정합 실패 개선 설정 5개를 전체 입력에서 비교한다. 기본은 앞 30장이므로 전체 비교에는 `--limit 0`을 붙인다. 분석용 단계이며 이후 정합은 1번의 best.json을 사용한다.

```powershell
python tools/3-2_akaze_failure_compare.py --limit 0
```

3. 전체 이미지를 정합한다. `registration` 폴더에 저장된다.

```powershell
python tools/3-3_akaze_registration.py
```

4. 정합 GUI에서 양호·불량 판정을 저장하고 창을 닫는다. 수동 검토를 생략하면 자동 승인된 결과를 기준으로 후보를 추출한다.

```powershell
python tools/3-3_akaze_review_ui.py
```

5. 최초 학습용 trainval 후보를 추출한다. background를 포함하며 자동으로 `defects_trainval`에 저장된다.

```powershell
python tools/3-4_akaze_defect_candidates.py --split trainval --no-classifier
```

6. trainval 후보로 분류기를 학습한다. 기본 모델 `outputs/akaze_inspection/classifier/model.yml`이 이미 있으면 다음 단계로 진행한다. 재학습 시에는 `--out`으로 새 모델 경로를 지정하고 이후 추출에 `--classifier`로 그 경로를 지정한다.

```powershell
python tools/3-4_akaze_roi_classifier.py --candidates outputs/akaze_inspection/defects_trainval
```

7. 전체 이미지의 후보 추출·종류 예측·평가를 실행한다. background 후보는 최종 BBox에서 제외하며 `defects`에 저장한다.

```powershell
python tools/3-4_akaze_defect_candidates.py
```

8. 전체 결과를 GUI에서 확인한다.

```powershell
python tools/3-4_akaze_defect_review_ui.py
```

전체 결과에는 학습용 trainval이 포함된다. 최종 성능은 아래 test 전용 결과로 확인한다. 학습 데이터나 후보 추출 설정을 바꾸면 분류기를 재학습한다.

### 9.6 test 데이터만 실행하는 순서

`test.txt`에 포함된 평가용 이미지만 처리한다. 위에서 만든 best.json과 분류기 모델을 재사용한다. 두 파일이 준비되어 있다면 다음 명령어를 순서대로 실행한다.

1. test 이미지만 정합한다. 출력은 자동으로 `registration_test`가 된다.

```powershell
python tools/3-3_akaze_registration.py --split test
```

2. test 정합 GUI에서 판정을 저장하고 창을 닫는다. GUI 입력 경로는 아래처럼 지정한다.

```powershell
python tools/3-3_akaze_review_ui.py --results outputs/akaze_inspection/registration_test
```

3. test 후보 추출·종류 예측·평가를 실행한다. 입력은 자동으로 `registration_test`, 출력은 `defects_test`가 된다.

```powershell
python tools/3-4_akaze_defect_candidates.py --split test
```

4. test 결과를 GUI에서 확인한다.

```powershell
python tools/3-4_akaze_defect_review_ui.py --root outputs/akaze_inspection/defects_test
```

최종 지표는 `outputs/akaze_inspection/defects_test/evaluation.json`에 저장된다. 분류 없이 위치 후보만 확인하려면 3번 대신 아래 명령어를 실행한다. 같은 `defects_test` 결과가 갱신된다.

```powershell
python tools/3-4_akaze_defect_candidates.py --split test --no-classifier
```

`--aligned`·`--out`을 직접 지정하면 해당 경로가 우선한다. 3-4의 `--split trainval`은 `registration`을 읽고 `defects_trainval`에 저장한다. 옵션 없는 실행은 전체 범위다.

### 9.7 코드 자체 검증 명령어

데이터셋의 test 평가와 별도로 코드 자체 검증을 실행할 수 있다.

```powershell
python tools/3-3_akaze_registration.py --self-check
python tools/3-4_akaze_defect_candidates.py --self-check
python tools/check_akaze_overwrite.py
```

덮어쓰기 검증은 임시 폴더에서 3-2·3-3·3-4를 두 번씩 실행한다. CSV 재저장, 과거 생성 파일 정리, 수동 판정·메모 유지와 test 기본 경로를 확인한다. 입력 오류·제외 경로를 사용하며 실제 데이터셋 결과는 변경하지 않는다. 전체 데이터 재처리·GUI 확인과 변경 후 성능 재평가는 별도로 실행해야 한다.

변경 후 위 세 검증 명령어가 모두 통과했다. 실제 test 이미지 `00041200` 한 장도 임시 경로에서 정합과 분류 없는 후보 추출을 두 번 실행해 PNG·JSON·CSV 재저장을 확인했다. 전체 test 평가와 분류기를 적용한 재실행, GUI 동작은 이번 검증에 포함하지 않았다.
