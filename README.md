# 261104 MachineVision

머신비전 산업응용 프로젝트 저장소입니다.

## Streamlit 검사 결과 대시보드

프로젝트 루트의 PowerShell에서 실행합니다. 후보 추출 단계가 저장한 결과를 조회합니다.

```powershell
conda activate pcb
python -m pip install "streamlit>=1.56,<2"
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

브라우저에서 `http://127.0.0.1:8501`을 엽니다. 결과 폴더 선택, 검사 ID·상태·예측 종류 필터, 후보 통계, 4분할 이미지와 저장된 평가 결과를 확인할 수 있습니다.

**분석 보고서** 탭에서 조회 범위를 선택해 보고서를 생성하고 HTML로 다운로드하거나 프로젝트에 저장할 수 있습니다. 프로젝트 저장 위치는 `outputs/akaze_inspection/reports`입니다.

실행 전 준비와 데이터 범위는 [Streamlit 사용 안내](docs/5-1_streamlit_dashboard.md)에 정리했습니다.

## 참고 자료
- `머신비전_산업응용_Vision_취업포트폴리오_프로젝트15선.html` : 프로젝트 후보 15선
