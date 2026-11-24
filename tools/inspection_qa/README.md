# 검사 결과 질문 응답 · mock 우선

Streamlit과 분리된 응답 코드다. 기존 화면·검사 결과·가중치는 수정하지 않으며 외부 패키지 추가도 필요 없다.

| 파일 | 역할 |
|---|---|
| `recommended_questions.py` | 채택한 7개 질문의 ID와 추천 칩 문구 |
| `inspection_context.py` | 시스템 JSON을 읽어 전체/조회 조건의 숫자와 이미지별 정보를 정리 |
| `mock_model.py` | 규칙 기반 답변과 스트리밍용 문자열 조각 생성 |
| `model_factory.py` | `mock` 또는 `ollama/모델명` 선택 및 동일한 스트리밍 인터페이스 |
| `cli.py` | 화면에 연결하지 않고 터미널에서 확인하는 실행 예제 |

## 실행

프로젝트 루트에서 실행한다. `--run`을 생략하면 최신 완료 YOLO 시스템 평가를 사용한다.

```powershell
python -m tools.inspection_qa.cli --question "현재 검사 결과를 요약해줘"
python -m tools.inspection_qa.cli --question "short 검출 성능은 어때?"
python -m tools.inspection_qa.cli --question "이미지 00041000의 결과를 설명해줘"
python -m tools.inspection_qa.cli --question-id filtered --question "현재 검색 조건의 결과를 요약해줘" --selected-ids 00041000
```

`--split val`, `--iou 0.5`, `--run outputs/yolo_resplit_experiment/system_실제날짜시간`도 지정할 수 있다. 선택한 split에 없는 ID는 거부한다. `--selected-ids`를 값 없이 사용하면 조회 0건이며, 옵션을 생략하면 전체다.

## Streamlit 화면 연결

`streamlit_panel.py`가 화면 연결을 담당하며, 현재 YOLO 검사 화면의 전체 지표 아래에 표시된다. 추천 질문 칩 → 질문 입력 폼 → 답변 영역 순서다. 칩은 입력 문장을 채우며 `질문하기`를 눌러야 응답한다. 이미지 질문은 현재 조회 목록의 첫 ID를 넣어주며 직접 수정할 수 있다.

사이드바의 **답변 모델**에서 `mock` 또는 `Ollama`를 선택한다. Ollama를 선택하면 모델명 입력칸이 표시된다. 선택만으로 서버를 호출하지 않으며 질문 제출 시 호출한다. 답변은 마지막 한 개만 유지하고 실행·split·IoU·검색 범위·모델 변경 시 지운다. 대화 이력은 저장하지 않는다.

```python
from tools.inspection_qa import create_model, load_context, QUESTIONS

context = load_context(run_path, split="test", iou=.3, selected_ids=filtered_image_ids)
model = create_model("mock")
chunks = model.stream(question, context, question_id=None)
# 이후 Streamlit 응답 영역에서 st.write_stream(chunks)로 연결한다.
```

코드에서 추천 질문의 `QUESTIONS` key를 `question_id`로 넘기면 표현을 해석할 필요 없이 해당 답변을 선택한다. 화면은 사용자가 칩 문장을 수정할 수 있으므로 제출한 문장을 해석한다. `image` 질문은 문장에 8자리 이미지 ID가 있어야 하며, 없으면 입력을 안내한다. 타이핑한 자유 질문은 정한 문구와 간단한 유사 표현만 지원한다. 지원 밖 질문과 원인 추정에는 안내 답변을 준다.

전체 질문은 선택한 test/val·IoU 전체 기준이다. `filtered` 질문만 전달받은 조회 ID 목록 기준이다. 전체 성능을 검색 조건의 성능으로 바꾸지 않는다. mock의 스트리밍은 완성된 답변을 조각으로 출력하는 것으로 실제 AI 생성이 아니다.

## Ollama로 교체

결함 성능 질문은 short뿐 아니라 open(단선), mousebite(마우스바이트), spur(돌기), copper(구리 찌꺼기), pin-hole(핀홀)도 지원한다. 예: `단선 검출 성능이 어때?`, `PIN HOLE 성능은?`. 영문 대소문자·공백·하이픈을 처리하며 한 번에 한 종류를 지정한다. Ollama에도 질문한 종류의 실제 수치를 근거로 전달한다.

Windows에서는 Ollama를 설치·실행하고 모델을 내려받아야 한다. 예시:

```powershell
ollama pull qwen3:4b
ollama ls
```

Streamlit의 답변 모델을 `Ollama`로 바꾸고 모델명에 `qwen3:4b`를 입력한다. 모델명 입력칸에는 `ollama/` 접두사를 붙이지 않는다. 로컬 API 주소는 `http://localhost:11434`다. Windows 앱은 보통 백그라운드에서 서버를 실행하며, 서버가 실행되지 않은 경우에만 별도 터미널에서 `ollama serve`를 실행한다. 현재 연결 코드는 표준 라이브러리만 사용하므로 Python `ollama` 패키지나 로컬 API 키는 필요 없다.

나중에 로컬 Ollama 서버와 사용할 모델을 준비한 다음 선택 문자열만 바꾼다.

```python
model = create_model("ollama/설치된모델명")
```

```powershell
python -m tools.inspection_qa.cli --model "ollama/설치된모델명" --question "short 검출 성능은 어때?"
```

기본 주소는 `http://localhost:11434`이며 다른 주소는 `create_model(name, base_url=...)`로 전달한다. 표준 라이브러리로 공식 `/api/chat` 스트리밍 응답을 읽는다. 질문에 필요한 mock의 사실 근거만 전달하며 전체 이미지 목록이나 원본 파일 경로는 전송하지 않는다. 응답 오류·타임아웃·완료 신호 누락은 오류로 알린다. Ollama 모델의 답변 정확성은 실제 연결 후 별도로 확인해야 한다.

## 테스트

```powershell
python -m unittest discover -s tools -p test_inspection_qa.py
```

7개 질문, 전체/필터 범위 분리, 빈 조회, 잘못된 ID, 미지원 질문, 모델 선택 및 모의 Ollama 스트림을 검사한다. 실제 Ollama 설치·서버 호출은 하지 않는다.
