"""추천 칩·질문 폼·스트리밍 답변 영역. 검사 화면에서 show()로 연결한다."""

import streamlit as st

from . import create_model, load_context, QUESTIONS


def fill_question(first_image_id):
    key = st.session_state.get("inspection_qa_chip")
    if key:
        question = QUESTIONS[key]
        if key == "image" and first_image_id:
            question = f"이미지 {first_image_id}의 결과를 설명해줘"
        st.session_state["inspection_qa_question"] = question


def show(run, split, iou, selected_ids):
    provider = st.sidebar.selectbox("답변 모델", ["mock", "Ollama"], key="inspection_qa_provider")
    model_name = st.sidebar.text_input("Ollama 모델명", placeholder="설치된 모델명", key="inspection_qa_model_name") if provider == "Ollama" else ""
    model = "mock" if provider == "mock" else f"ollama/{model_name.strip()}"
    context_key = (str(run), (run / "summary.json").stat().st_mtime_ns, split, str(iou), tuple(selected_ids), model)
    saved = st.session_state.get("inspection_qa_answer")
    if saved and saved["context_key"] != context_key:
        st.session_state.pop("inspection_qa_answer", None)
    with st.container(border=True):
        st.subheader("검사 결과에 질문하기")
        st.caption("추천 질문을 선택하면 입력창에 채워집니다. 내용을 확인한 뒤 질문하기를 누르세요.")
        st.pills("추천 질문", list(QUESTIONS), format_func=QUESTIONS.get, key="inspection_qa_chip",
                 on_change=fill_question, args=(selected_ids[0] if selected_ids else None,))
        with st.form("inspection_qa_form"):
            question = st.text_input("질문", key="inspection_qa_question", placeholder="검사 결과에 대해 질문해주세요")
            submitted = st.form_submit_button("질문하기")
        st.caption(f"{split} · IoU {iou} · 답변 모델: {model}. 조회 조건 요약을 제외한 질문은 전체 범위 기준입니다.")
        if provider == "mock":
            st.caption("mock은 저장된 숫자로 답하며, 완성된 답변을 나눠 출력합니다.")
        else:
            st.caption("로컬 Ollama 서버와 입력한 모델이 준비되어 있어야 합니다. 실제 AI 답변은 원본 수치와 함께 확인해주세요.")
        if submitted:
            st.session_state.pop("inspection_qa_answer", None)
            if not question.strip():
                st.warning("질문을 입력해주세요.")
            elif provider == "Ollama" and not model_name.strip():
                st.warning("Ollama 모델명을 입력해주세요.")
            else:
                slot = st.empty()
                try:
                    context = load_context(run, split=split, iou=float(iou), selected_ids=selected_ids)
                    with slot.container(), st.chat_message("assistant"):
                        answer = st.write_stream(create_model(model).stream(question, context))
                    st.session_state["inspection_qa_answer"] = dict(question=question, answer=answer, context_key=context_key)
                except (OSError, ValueError, KeyError, RuntimeError) as exc:
                    slot.empty()
                    st.error(f"답변을 생성하지 못했습니다. {exc}")
        elif st.session_state.get("inspection_qa_answer"):
            saved = st.session_state["inspection_qa_answer"]
            st.caption(f"질문: {saved['question']}")
            with st.chat_message("assistant"):
                st.markdown(saved["answer"])
