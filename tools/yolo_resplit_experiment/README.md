# YOLO11s 재분할 실험

프로젝트 루트에서 기존 YOLO용 Python 환경으로 실행합니다.

```powershell
python tools/yolo_resplit_experiment/1_prepare.py
```

- 이미지·변환 정보 입력: `dataset/warped_persp0/images` 및 `labels/*.json`
- 정답 라벨·목록 입력: `dataset/DeepPCB/PCBData` (기본 1,499장)
- 기존 `DeepPCB-warped-detection`은 사용하지 않습니다. 원본 라벨을 H 행렬로 변환해 YOLO 라벨을 새로 만듭니다.
- 새 데이터: `dataset/DeepPCB-resplit`
- 보고서: `outputs/yolo_resplit_experiment/prepare_날짜시간/`
- 비율: 그룹별 train 70% / val 15% / test 15%, seed 42
- 그룹마다 정수로 반올림하므로 전체 장수는 근사 비율입니다.
- 기존 출력 폴더가 있으면 중단하며 원본 데이터·가중치·GUI는 변경하지 않습니다.
- `group_counts.csv`는 그룹별 이미지 수, `class_counts.csv`는 split별 결함 박스 수입니다.
- 결함 종류 비율은 강제로 맞추지 않고 보고서로 확인합니다.

각 그룹이 모든 split에 들어가는 실험이며, 처음 보는 기판 그룹에 대한 평가가 아닙니다.
원래 test에 있던 이미지도 새 train에 들어갑니다. 기존 공식 split 점수와 직접 비교하지 마세요.
완전히 동일한 픽셀 이미지는 같은 split에 묶습니다. 현재 입력은 원본 ID당 변형 이미지 하나인 데이터셋입니다.
같은 원본의 다른 변형 이미지를 추가할 경우 원본 ID로 묶는 처리가 별도로 필요합니다.
새 split은 한 번 생성하고 고정한 채 val에서만 설정을 조정합니다.

이후 기존 학습 코드를 새 경로로 실행할 수 있습니다(학습 코드는 현재 CUDA GPU를 요구합니다).

```powershell
python tools/6-4_train_yolo.py train --model yolo11s.pt --dataset dataset/DeepPCB-resplit --runs outputs/yolo_resplit_experiment/training --smoke
python tools/6-4_train_yolo.py train --model yolo11s.pt --dataset dataset/DeepPCB-resplit --runs outputs/yolo_resplit_experiment/training
```

기존 best.pt나 resume을 사용하지 않습니다. 별도 하이퍼파라미터 실험은 기준 학습 이후 진행합니다.
