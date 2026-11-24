# Streamlit · YOLO 검사 결과

프로젝트 루트 `PCB_AOI`에서 실행한다.

```powershell
conda activate pcb
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

브라우저에서 `http://127.0.0.1:8501`을 연다. 종료는 터미널에서 Ctrl+C.

## 결과 선택

기본 입력은 `outputs/yolo_resplit_experiment/system_*/`의 최신 완료 시스템 평가다. 필요한 파일은 `summary.json`, `routed_predictions.json`, `per_image.json`이며, summary에 기록된 두 학습 manifest와 aligned 예측 파일도 같은 경로에 있어야 한다. RF 검사 결과와 모델 비교 메뉴는 표시하지 않는다. 기존 outputs 파일은 삭제하지 않는다.

시스템 결과가 없으면 [6-5 문서의 재실행 명령](6-5_yolo_resplit_inverse_vs_forward_H.md)을 먼저 실행한다. 이 화면은 저장 결과를 조회하며 정합·학습·추론을 새로 실행하지 않는다.

## 화면 구성

- 왼쪽: YOLO 실행 폴더, 새로고침, 이미지 데이터셋 경로, test/val, IoU 0.3/0.5, ID 검색, 정방향/예비 모델, 오류·short 필터.
- 상단: 선택한 val/test 전체의 F1·Precision·Recall, 전체 장수, 필터에 해당하는 조회 장수. 전체 성능은 검색 필터로 바뀌지 않는다.
- 지표 아래 질문 영역: 7개 추천 질문 칩, 질문 입력 폼, 스트리밍 답변. 칩은 문장을 채우고 `질문하기`를 눌러 제출한다. 사이드바의 답변 모델에서 mock/Ollama와 Ollama 모델명을 선택한다. 기본 mock은 네트워크 없이 저장된 숫자를 사용한다. 조회 조건 요약만 현재 필터 기준이며 나머지는 선택한 val/test 전체 기준이다. 범위·모델을 바꾸면 이전 답변은 지운다.
- 검사 현황: 이미지별 모델·상태·예측 수·TP·FP·FN, 결함별 예측 수, 조회 목록 CSV 다운로드.
- 이미지 상세: 틀어진 원본 정답 / 정합 영상 예측 / 틀어진 좌표의 최종 예측. 초록은 정답, 빨강은 예측과 confidence. 예비 경로는 정합 화면 대신 안내를 표시한다.
- 평가 결과: 전체·종류별 점수와 전체 평가 JSON 다운로드.

이미지는 `dataset/DeepPCB-resplit/{warped_inverse_H,aligned_H}`에서 읽는다. 다른 위치라면 왼쪽 이미지 데이터셋 경로를 변경한다. 학습 manifest의 이미지 SHA256을 검증하며, 정합 이미지가 다르면 원본과 학습 H로 메모리에서 재생성한 결과가 학습 해시와 일치할 때만 표시한다. 원본은 변경하지 않는다.

이미지 표시가 실패하면 경로·해시 경고를 표시하며, 이미지 파일이 없어도 저장된 점수와 목록은 조회할 수 있다.

## 확인

```powershell
python -m unittest discover -s tools -p test_yolo_dashboard.py
python tools/5-1_check_streamlit_dashboard.py
```
