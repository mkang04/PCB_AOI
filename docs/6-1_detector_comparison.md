# DeepPCB RF · RF-DETR · YOLO 비교 실행

## 실험 구성

- 팀원이 정한 split(공식 test 유지, trainval에서 그룹 비율대로 val 150장, seed 42)을 `4-0_deeppcb_to_yolo.py prepare`가 공식 목록으로 다시 계산해 사용한다. 사용한 split은 결과 폴더의 `split_list.csv`에 남는다. train 850장, val 150장, test 499장이다. 팀 데이터셋 기준(spec_version 2)에 따라 짝이 안 맞는 44000020을 공식 test 500장에서 제외했다.
- 세 방법 모두 `dataset/warped_persp0/images`의 동일한 틀어진 이미지를 입력으로 사용한다. split CSV를 다시 추첨하지 않는다.
- 원본 GT의 네 모서리를 `test_to_warped` H로 변환한 뒤 축 정렬 bbox로 감싸고 이미지 경계에 자른다. 면적이 0인 박스는 제외하고 manifest에 기록한다.
- 클래스는 `0 open`, `1 short`, `2 mousebite`, `3 spur`, `4 copper`, `5 pin-hole`이다. RF의 내부 배경 0 및 결함 1~6은 공통 결과에서 변환한다.
- H는 데이터 라벨 생성과 RF 출력 좌표 환산에만 사용한다. RF-DETR의 입력 특징에는 넣지 않는다.
- 기존 split은 같은 group의 이미지를 train과 val에 포함할 수 있다. 이 비교는 기존 split 조건의 성능을 측정한다. 새로운 PCB group에 대한 일반화 성능은 별도 group 단위 분할 실험이 필요하다.

## 1. 로컬 공통 데이터 준비

프로젝트 최상위 `PCB_AOI` 폴더의 기존 `(pcb)` 환경에서 실행한다. 기존 데이터 폴더와 split CSV가 있어야 한다.

```powershell
python tools/4-0_deeppcb_to_yolo.py prepare
```

생성 위치는 `dataset/DeepPCB-warped-detection`이다. 다음 파일을 확인한다.

- `manifest.json`에 split·이미지·라벨 해시, H, GT, 잘린 박스 기록을 저장한다.
- `train`, `val`, `test` 아래 `images`와 `labels`에 YOLO 형식 데이터를 저장한다. RF-DETR도 이 형식을 직접 읽는다.
- `train_ids.txt`가 RF 재학습 대상을 고정한다.
- `previews`의 PNG 20장을 눈으로 확인한다. 저장한 YOLO txt를 다시 읽어 그린 박스이며 6개 결함 종류를 포함한다. test는 미리보기에 사용하지 않는다.
- 공식 목록과 CSV의 ID·개수·중복·test 일치, 이미지 크기, 클래스·좌표, split 간 동일 픽셀 이미지를 검사한다. 빈 라벨은 유효하다.

완료된 데이터 폴더는 재실행으로 지우지 않는다. 입력을 수정했으면 새 데이터 이름을 지정한다.

```powershell
python tools/4-0_deeppcb_to_yolo.py prepare --output dataset/DeepPCB-warped-detection-v2
```

## 2. RF train 850장 재학습

기존 정합 결과와 수동 판정을 그대로 사용한다. 정합 설정과 후보 추출 설정은 기존 기본값으로 고정한다. 처리 시간까지 비교하려면 아래 순서로 정합을 다시 실행한다. 기존 정합을 사용하면 성능 평가는 가능하며, 시간 기록이 없는 항목은 `None`으로 남는다.

```powershell
python tools/3-2_akaze_registration.py
python tools/3-2-1_akaze_review_ui.py
python tools/3-2_akaze_registration.py --split test
python tools/3-2-1_akaze_review_ui.py --split test
python tools/6-3_compare_detectors.py rf
```

검토 GUI에서는 필요한 수동 판정을 저장하고 창을 닫는다. `rf` 명령은 다음 과정을 순서대로 수행한다.

1. 최신 trainval 정합에서 분류 전 후보를 추출한다.
2. `train_ids.txt`의 850장에 해당하는 후보만 사용해 RF를 새로 학습한다. 정합 승인·후보 조건에 따라 실제 학습에 사용된 이미지 수는 더 적을 수 있다. 요청 ID와 실제 사용 ID, 클래스별 후보 수는 모델 옆 JSON에 기록된다.
3. 새 RF로 trainval과 test 후보를 분류한다. trainval 결과에서 val 150장만 공통 평가에 사용한다.
4. 템플릿 좌표의 예측 bbox를 알려진 H로 warped 좌표에 환산한다.
5. `outputs/rf_comparison_날짜시간/predictions.json`과 CSV를 저장한다.

기존 코드가 흰 이미지 예외 처리로 원본 test 이미지를 사용한 경우, 공통 비교에서는 해당 이미지를 처리 실패로 집계한다. 세 방법의 warped 입력 조건을 맞추기 위한 처리이며 오류 사유에 기록한다. 정합 실패·미승인·결과 누락도 실패로 집계한다.

RF 모델만 직접 학습할 때는 다음 명령을 사용한다. `후보폴더`는 분류 전 trainval 후보 결과의 실제 경로로 바꾼다. 기존 모델 경로는 재사용하지 않는다.

```powershell
python tools/3-3-2_akaze_roi_classifier.py --candidates 후보폴더 --train-list dataset/DeepPCB-warped-detection/train_ids.txt --out outputs/akaze_inspection/classifier/model_train850.yml
```

## 3. Colab에 준비할 파일

Drive의 `내 드라이브/PCB_AOI`에 다음 항목을 올린다.

```text
PCB_AOI/
  tools/                         Python 파일 전체와 6-1_split_relabel.ipynb
  requirements-rfdetr.txt
  outputs/                       학습 시작 후 생성
```

Colab의 `/content/dataset`에 기존 raw와 warped 데이터를 압축 해제한다. warped 데이터는 로컬에서 사용한 것과 동일해야 한다.

```text
/content/dataset/
  PCBData/
    trainval.txt
    test.txt
    group.../
  warped_persp0/
    images/
    labels/
```

이미 생성한 `DeepPCB-warped-detection` 폴더 전체를 압축해 옮겨도 된다. 이 경우 Colab 데이터 준비 셀은 해시를 검증하고 재사용한다. `/content`의 데이터는 런타임 초기화 후 다시 준비해야 한다. 학습·검출 결과는 Drive 경로에 저장한다.

## 4. Colab 실행 순서

`tools/6-1_split_relabel.ipynb`를 열고 위에서 아래로 실행한다. 런타임은 T4 GPU를 선택한다. 경로는 노트북의 경로 지정 셀에서 한 번 수정한다. 알고리즘 코드는 `.py`에 있고 노트북은 GPU·Drive 연결, 실행, 미리보기 역할을 한다.

직접 명령을 입력하는 경우 아래 순서를 따른다. 노트북 셀의 `!`는 Colab에서 명령을 실행하는 표시다.

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
%cd /content/drive/MyDrive/PCB_AOI
!nvidia-smi
!python -m pip install -r requirements-rfdetr.txt
!python tools/4-0_deeppcb_to_yolo.py prepare --src /content/dataset/PCBData --warped /content/dataset/warped_persp0 --output /content/dataset/DeepPCB-warped-detection
!python tools/6-2_train_rfdetr.py train --smoke --dataset /content/dataset/DeepPCB-warped-detection
!python tools/6-2_train_rfdetr.py train --dataset /content/dataset/DeepPCB-warped-detection
!python tools/6-2_train_rfdetr.py predict --dataset /content/dataset/DeepPCB-warped-detection
```

데이터 준비는 처음 한 번 실행한다. 이후에는 노트북의 재사용 검증 셀을 사용한다. GPU나 패키지 오류가 있으면 smoke 결과부터 확인한다.

본 학습 설정은 RFDETRSmall, 640, seed 42, batch 4 × accumulation 4, FP16, 최대 100 epoch, val mAP 기준 best, early stopping patience 15다. 비교 입력 크기를 고정하기 위해 multi-scale을 끈다. test 자동 평가는 학습 중 실행하지 않는다. 메모리가 부족하면 2×8, 1×16으로 재시도하고, 해당 시점의 `last.ckpt`가 있으면 재개한다. epoch 중간에 중단됐으면 마지막 완료 epoch부터 이어진다.

`outputs/rfdetr/rfdetr_날짜시간`에 실험 설정, GPU·라이브러리 버전, 시도 기록을 저장한다. `attempt_*`에 `metrics.csv`, TensorBoard 로그, `learning_curves.png`, `checkpoint_best_total.pth`, optimizer·scheduler 상태가 포함된 `last.ckpt` 및 주기별 checkpoint가 저장된다. smoke는 별도 `smoke_날짜시간`에 저장하며 최종 비교 대상에서 제외한다.

연결이 끊긴 경우 실제 경로로 바꾸어 재개한다.

```bash
!python tools/6-2_train_rfdetr.py train --dataset /content/dataset/DeepPCB-warped-detection --resume outputs/rfdetr/rfdetr_날짜시간/attempt_1_batch4/last.ckpt
```

## 5. 공통 최종 평가와 보고서

Colab의 `outputs/rfdetr/predictions_날짜시간` 결과 폴더를 로컬 프로젝트의 같은 위치로 복사한다. RF와 RF-DETR 결과가 모두 있으면 다음 명령으로 각 최신 완료 결과를 비교한다.

```powershell
python tools/6-3_compare_detectors.py compare
python -m streamlit run streamlit_app.py
```

대시보드 왼쪽의 `화면`에서 `모델 비교`를 선택한다. 비교 표, 종류별 Recall, 오류 이미지와 환경 정보를 확인하고 HTML/CSV를 내려받을 수 있다. HTML에는 오류 이미지가 포함된다.

- confidence는 val 150장에서 0.05~0.95를 0.05 간격으로 탐색한다. class-aware micro F1@IoU 0.3이 최대인 값을 고르며 동률이면 낮은 값을 사용한다.
- RF에는 confidence 임계값을 적용하지 않는다.
- 주 결과는 test 499장 전체다. 처리 실패 이미지는 예측 0개로 평가하며 모든 정답을 FN에 넣는다.
- 공통 처리 성공 이미지 교집합 성능과 각 방법의 처리 성공률을 함께 저장한다. 일부 성공 이미지에 한정된 지표임을 표시한다.
- 위치만 보는 매칭과 종류까지 일치해야 하는 매칭에 기존 IoU 내림차순 일대일 greedy 함수를 사용한다. 주 IoU는 0.3, 보조는 0.5다.
- 종류별 Recall, 이미지별 TP/FP/FN, 실패 이유, 오류 예시를 저장한다.
- 처리 시간은 파일 읽기·쓰기를 제외한 전처리+추론+후처리다. RF는 정합과 후보 추출 시간을 합산한다. 기존 결과에 시간이 없으면 미측정으로 남긴다. CPU RF와 GPU RF-DETR의 환경을 보고서에서 함께 확인한다.

`outputs/detector_comparison/comparison_날짜시간` 아래 `comparison.json`, `summary.csv`, `per_image.json`, `report.html`, `examples`가 생성된다. 모든 실행 결과는 새 날짜·시간 폴더로 보존된다.

## 6. 팀원의 YOLO 결과 추가

YOLO도 준비된 `DeepPCB-warped-detection/data.yaml`과 동일한 클래스 순서를 사용한다. 학습은 train, best 선택은 val로 수행한다. 비교용 val/test 추론은 confidence 0.05까지 보존한다. 박스는 warped 이미지의 픽셀 xyxy다.

팀원 코드에서 각 이미지 추론 후 다음 형식의 목록을 만든다. 성공했지만 검출이 없으면 `status='ok'`, `predictions=[]`를 저장한다. 추론 실패는 `status='failed'`, `predictions=[]`와 오류 사유를 저장한다. val 150장과 test 499장을 모두 포함해야 한다.

```python
import sys
from pathlib import Path
sys.path.insert(0, 'tools')
from detection_experiment import load_manifest, prediction_bundle, save_predictions
from run_paths import create_run_directory

dataset = Path('dataset/DeepPCB-warped-detection')
manifest = load_manifest(dataset)
# images는 팀원 추론 루프에서 채운 649개의 이미지별 결과다.
# 한 항목의 예시
# {'id': '00041200', 'split': 'test', 'status': 'ok', 'time_ms': 12.3,
#  'error': None, 'predictions': [{'class_id': 0, 'bbox': [10, 20, 30, 40], 'score': .8}]}
bundle = prediction_bundle(manifest, 'yolo', images, provenance={
    'model': '팀원 모델명과 버전',
    'hardware': {'device': 'cuda', 'gpu': '실제 GPU명'},
    'training': {'seed': 42, 'split_hash': manifest['split_hash']},
    'minimum_score': .05,
})
output, _ = create_run_directory(Path('outputs/yolo_predictions'))
save_predictions(output, bundle, manifest)
```

세 결과 파일의 실제 경로를 지정해 비교한다. RF-DETR과 YOLO의 confidence는 각각 val에서 선택한다.

```powershell
python tools/6-3_compare_detectors.py compare --predictions outputs/rf_comparison_날짜시간/predictions.json outputs/rfdetr/predictions_날짜시간/predictions.json outputs/yolo_predictions_날짜시간/predictions.json
```

## 7. 코드 검증

### Windows·Colab 라벨 줄바꿈 차이

이미지와 GT 내용이 같아도 Windows CRLF와 Colab LF의 라벨 파일 해시가 다를 수 있다. 다른 환경에서 사용한 `manifest.json`을 함께 받아 다음 옵션을 추가한다.

```powershell
python tools/6-3_compare_detectors.py compare --predictions rf_predictions.json yolo_predictions.json rfdetr_predictions.json --compatible-manifests manifest_colab.json
```

각 예측 JSON과 manifest 파일은 실제 경로로 지정한다. 코드는 이미지 해시·클래스·split·H·GT 좌표·상대 경로 일치를 확인하고 라벨 파일의 차이가 LF/CRLF에 한정되는지 로컬 파일로 검증한다. 원본 예측 파일의 해시는 보존하며 승인된 데이터셋 해시들을 `comparison.json`의 `verified_dataset_hashes`에 기록한다. 내용이 다르면 비교를 중단한다. 로컬 공통 데이터셋의 기본 경로가 다르면 `--dataset`도 지정한다.

```powershell
python tools/check_detector_comparison.py
python tools/3-3-2_akaze_roi_classifier.py --self-check
python tools/3-2_akaze_registration.py --self-check
python tools/3-3_akaze_defect_candidates.py --self-check
python tools/5-1_check_streamlit_dashboard.py
```

공통 검사에는 좌표 변환·회전·경계 절단, 잘못된 클래스와 점수, 중복 ID, 틀린 종류의 FP/FN, 실패 FN, confidence 동률, 결과 저장·해시 변경 감지, HTML 이미지 포함, 메모리 부족 재시도와 full checkpoint 전달이 포함된다. 실제 GPU 학습 동작 확인은 Colab smoke 셀로 수행한다.

RF-DETR 1.12.1의 공식 YOLO 데이터 입력, 학습 설정 및 full checkpoint API에 맞춘다. 설치된 정확한 전체 패키지 버전은 실행마다 저장된다. [공식 저장소](https://github.com/roboflow/rf-detr), [배포 패키지](https://pypi.org/project/rfdetr/1.12.1/)
