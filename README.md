# 261104 MachineVision

머신비전 산업응용 프로젝트 저장소입니다.

## Streamlit 검사 결과 대시보드

프로젝트 루트의 PowerShell에서 실행합니다. YOLO 재분할 시스템이 저장한 검사 결과를 조회합니다.

```powershell
conda activate pcb
python -m pip install "streamlit>=1.56,<2"
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

브라우저에서 `http://127.0.0.1:8501`을 엽니다. YOLO 결과 폴더와 test/val 범위, 검사 ID, 정방향/예비 모델, 오류·short 필터를 선택할 수 있습니다.

**검사 현황·이미지 상세·평가 결과**에서 검사 목록, 원본·정합·최종 예측 이미지, 전체·종류별 점수를 확인하고 CSV/JSON을 다운로드합니다. 모델 비교 메뉴는 제거했습니다.

실행 전 준비와 데이터 범위는 [Streamlit 사용 안내](docs/5-1_streamlit_dashboard.md)에 정리했습니다.

## 참고 자료
- `머신비전_산업응용_Vision_취업포트폴리오_프로젝트15선.html` : 프로젝트 후보 15선
