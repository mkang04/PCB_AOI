"""정해진 7가지 질문에 실제 검사 숫자로 답하는 mock. 추론·학습·네트워크 없음."""

import re

from .recommended_questions import QUESTIONS

DEFECT_ALIASES = {
    "open": ("open", "오픈", "단선", "끊김"),
    "short": ("short", "쇼트", "합선", "단락", "붙음"),
    "mousebite": ("mousebite", "마우스바이트", "갉아먹힘"),
    "spur": ("spur", "스퍼", "돌기"),
    "copper": ("copper", "코퍼", "구리찌꺼기", "동박찌꺼기"),
    "pin-hole": ("pinhole", "핀홀", "작은구멍"),
}


def number(value):
    return "계산 불가" if value is None else f"{value:.4f}"


def metrics_text(metrics):
    return (f"Precision {number(metrics['precision'])}, Recall {number(metrics['recall'])}, "
            f"F1 {number(metrics['f1'])}\n"
            f"정답 검출(TP) {metrics['tp']}개 · 오검출(FP) {metrics['fp']}개 · 미검출(FN) {metrics['fn']}개")


class MockModel:
    def answer(self, question, context, question_id=None):
        question = question.strip()
        if not question:
            return "질문을 입력해주세요."
        text = re.sub(r"\s+", "", question.lower())
        normalized = re.sub(r"[\s_-]+", "", question.lower())
        defects = [name for name, aliases in DEFECT_ALIASES.items() if any(
            re.search(r"(?<![a-z])" + r"[\s_-]*".join(map(re.escape, alias)) + r"(?![a-z])", question.lower())
            if alias.isascii() else alias in normalized for alias in aliases)]
        image_id = re.search(r"(?<!\d)\d{8}(?!\d)", question)
        if question_id is None:
            exact = next((key for key, value in QUESTIONS.items() if question == value), None)
            question_id = exact
            if question_id is None:
                if "왜" in text or "원인" in text:
                    return "현재 기록만으로 원인을 확정할 수 없습니다. 이미지와 정답 라벨을 확인해야 합니다."
                if image_id:
                    question_id = "image"
                elif defects:
                    question_id = "short"  # 기존 추천 칩 ID를 유지하고 대상 결함만 바꾼다.
                else:
                    aliases = (("filtered", ("검색조건", "필터", "조회조건")),
                               ("routing", ("예비", "배정")), ("missed", ("놓쳤", "놓친", "미검출종류")),
                               ("errors", ("오류이미지", "오검출", "미검출")), ("summary", ("요약", "전체성능")))
                    question_id = next((key for key, words in aliases if any(w in text for w in words)), None)
        if question_id not in QUESTIONS:
            return "지원하는 질문을 선택해주세요.\n" + "\n".join(f"- {q}" for q in QUESTIONS.values())
        scope = f"{context['split']} 전체 {context['total_images']}장 · IoU {context['iou']} · confidence {context['confidence']}"
        if question_id == "summary":
            answer = metrics_text(context["metrics"])
        elif question_id == "missed":
            rows = sorted(context["per_class"], key=lambda r: (-r["fn"], r["class_name"]))
            answer = "결함별 미검출 수입니다.\n" + "\n".join(
                f"- {r['class_name']}: FN {r['fn']}개, Recall {number(r['recall'])}" for r in rows)
            if not any(r["fn"] for r in rows):
                answer = "놓친 결함이 없습니다.\n" + answer
        elif question_id == "short":
            if len(defects) > 1:
                return "한 번에 한 종류의 결함을 지정해주세요. 예: open 검출 성능은 어때?"
            name = defects[0] if defects else "short"
            metrics = next((r for r in context["per_class"] if r["class_name"] == name), None)
            answer = f"{name} 검출 성능\n" + metrics_text(metrics) if metrics else f"{name}의 평가 기록이 없습니다."
        elif question_id == "errors":
            rows = sorted((r for r in context["images"] if r["fp"] + r["fn"]),
                          key=lambda r: (-(r["fp"] + r["fn"]), r["id"]))[:5]
            answer = "오류가 많은 이미지 최대 5장입니다.\n" + "\n".join(
                f"- {r['id']}: FP {r['fp']}개 / FN {r['fn']}개" for r in rows) if rows else "오검출·미검출이 없습니다."
        elif question_id == "routing":
            count = context["routes"].get("warped", 0)
            ratio = count / context["total_images"] * 100 if context["total_images"] else 0
            answer = (f"정방향 모델 {context['routes'].get('aligned', 0)}장, 예비 모델 {count}장({ratio:.1f}%)입니다.\n"
                      "예비 모델은 정합 영상을 사용하지 않고 틀어진 원본을 직접 검사합니다.")
        elif question_id == "filtered":
            view = context["view"]
            answer = f"현재 조회 조건에 해당하는 이미지 {view['image_count']}장, 예측 박스 {view['prediction_count']}개입니다.\n"
            answer += metrics_text(view["metrics"]) if view["image_count"] else "검색 결과가 없어 성능을 계산하지 않습니다."
            scope = f"{context['split']} 현재 조회 조건 · IoU {context['iou']} · 전체 성능과 별도 집계"
        else:
            if not image_id:
                return "확인할 8자리 이미지 ID를 입력해주세요. 예: 이미지 00041000의 결과를 설명해줘"
            row = next((r for r in context["images"] if r["id"] == image_id.group()), None)
            if row is None:
                return f"현재 {context['split']} 범위에 이미지 {image_id.group()}가 없습니다. 데이터 범위를 확인해주세요."
            names = ("open", "short", "mousebite", "spur", "copper", "pin-hole")
            classes = ", ".join(f"{names[int(k)]} {v}개" for k, v in row["predicted_classes"].items()) or "없음"
            model = "정방향" if row["model"] == "aligned" else "예비"
            answer = (f"이미지 {row['id']} · {model} 모델 · 상태 {row['status']}\n"
                      f"TP {row['tp']}개 / FP {row['fp']}개 / FN {row['fn']}개\n예측 종류: {classes}\n배정 기록: {row['reason']}")
        return f"{scope}\n\n{answer}\n\n근거: {context['run']}의 저장된 평가 결과"

    def stream(self, question, context, question_id=None):
        """st.write_stream에 전달 가능한 문자열 조각 iterator. 실제 모델 생성은 아니다."""
        answer = self.answer(question, context, question_id)
        for start in range(0, len(answer), 18):
            yield answer[start:start + 18]
