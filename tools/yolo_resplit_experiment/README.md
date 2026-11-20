# YOLO11s · 생성 시 split 고정, 예측 H로 라벨 생성

프로젝트 루트에서 기존 YOLO용 Python 환경으로 실행합니다.

```powershell
python tools/0-1_make_warped.py --out dataset/warped_rigid_split
```

- `0-1`에서 회전 이미지 생성과 그룹별 70/15/15 분할을 함께 수행합니다.
- split 목록은 `split_list.csv`, 그룹별 장수는 `group_counts.csv`에 저장합니다.
- 기본 회전은 ±15°이고 이동·크기·원근 변형은 없으며, 분할 seed는 42입니다.
- 이미지·변환 정보 입력: `dataset/warped_rigid_split/images` 및 `labels/*.json`
- 정답 라벨·목록 입력: `dataset/DeepPCB/PCBData` (기본 1,499장)
- `1_prepare`는 재분할하지 않습니다. `0-1`의 ID와 split을 그대로 유지합니다.
- 기존 `DeepPCB-warped-detection`과 생성 시 정답 H는 라벨 계산에 사용하지 않습니다.
- `dataset/DeepPCB-resplit/warped_inverse_H`: 틀어진 이미지와 예측 H의 역행렬로 만든 라벨.
- `dataset/DeepPCB-resplit/aligned_H`: H로 정합한 이미지와 해당 좌표계의 라벨.
- 두 폴더에 각각 `data.yaml`, `manifest.json`, `train/val/test` 이미지·라벨을 저장합니다.
- 박스는 네 모서리를 역 H로 옮긴 뒤 H로 변환합니다. 중간에 외접 사각형을 다시 회전하지 않아 박스가 불필요하게 커지는 것을 방지합니다.
- 이미지 밖으로 잘린 부분은 라벨에서도 제외하며, 완전히 사라진 박스는 기록 후 두 버전에서 제외합니다.
- 두 버전은 같은 ID의 split을 유지합니다. 같은 원본을 서로 다른 split으로 넣지 않습니다.
- 보고서: `outputs/yolo_resplit_experiment/prepare_날짜시간/`
- 비율: 그룹별 train 70% / val 15% / test 15%, seed 42
- 그룹마다 정수로 반올림하므로 전체 장수는 근사 비율입니다.
- 기존 출력 폴더가 있으면 중단하며 원본 데이터·가중치·GUI는 변경하지 않습니다.
- `group_counts.csv`는 그룹별 이미지 수, `class_counts.csv`는 split별 결함 박스 수입니다.
- 결함 종류 비율은 강제로 맞추지 않고 보고서로 확인합니다.

각 그룹이 모든 split에 들어가는 실험이며, 처음 보는 기판 그룹에 대한 평가가 아닙니다.
원래 test에 있던 이미지도 새 train에 들어갑니다. 기존 공식 split 점수와 직접 비교하지 마세요.
`0-1`은 완전히 동일한 원본 픽셀 이미지를 같은 split에 묶습니다. 현재 입력은 원본 ID당 변형 이미지 하나인 데이터셋입니다.
같은 원본의 다른 변형 이미지를 추가할 경우 원본 ID로 묶는 처리가 별도로 필요합니다.
새 split은 한 번 생성하고 고정한 채 val에서만 설정을 조정합니다.

정합과 라벨 생성은 다음 순서로 실행합니다. 경로의 실행 날짜·시간은 실제 값으로 바꾸세요.

```powershell
python tools/3-2_akaze_registration.py --warped dataset/warped_rigid_split --out outputs/akaze_inspection/registration_resplit --local-grid 0
python tools/3-2-1_akaze_review_ui.py --results outputs/akaze_inspection/registration_resplit_실제실행날짜시간
python tools/yolo_resplit_experiment/1_prepare.py --source dataset/warped_rigid_split --alignment outputs/akaze_inspection/registration_resplit_실제실행날짜시간
```

- 수동 보정 `manual_alignment.json`이 있으면 우선 사용하고, 없으면 자동 `diagnosis.json`의 전역 H를 사용합니다.
- 수동 기록이 있으면 정상 판정만, 없으면 자동 정상만 허용합니다. H 누락·불량·미승인은 중단하며 ID를 조용히 제외하지 않습니다.
- 여러 split을 따로 정합했다면 `--alignment <trainval실행폴더> <test실행폴더>`로 지정하세요. ID가 중복되는 실행은 차단합니다.
- `3-0`과 `3-2 --split trainval/test`는 새 warped 폴더의 목록을 우선 사용합니다.
- `--local-grid 0`은 단일 전역 H만으로 검토하기 위한 설정입니다. 국소 보정 기록이 있어도 라벨에는 전역 H만 사용합니다.
- 기존 출력 폴더는 덮어쓰지 않습니다. 재실험 시 새 `--out` 또는 `--dataset`을 지정하세요.

**예측 H로 만든 라벨에는 정합 오차가 포함됩니다.** H와 역 H를 왕복해도 독립적인 정답이 생기는 것은 아닙니다. test 점수는 이 라벨과의 일치도이며 독립적인 수작업 정답 기준의 성능이라고 보고하면 안 됩니다.
원본 라벨이 기준 `_temp`와 같은 좌표계라는 전제가 필요합니다.

이후 기존 학습 코드를 새 경로로 실행할 수 있습니다(학습 코드는 현재 CUDA GPU를 요구합니다).

```powershell
python tools/6-4_train_yolo.py train --model yolo11s.pt --dataset dataset/DeepPCB-resplit/warped_inverse_H --runs outputs/yolo_resplit_experiment/training_warped --smoke
python tools/6-4_train_yolo.py train --model yolo11s.pt --dataset dataset/DeepPCB-resplit/aligned_H --runs outputs/yolo_resplit_experiment/training_aligned --smoke
```

기존 best.pt나 resume을 사용하지 않습니다. 별도 하이퍼파라미터 실험은 기준 학습 이후 진행합니다.
