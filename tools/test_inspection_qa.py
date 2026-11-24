import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inspection_qa import create_model, load_context, QUESTIONS
from inspection_qa.inspection_context import aggregate


class InspectionQATest(unittest.TestCase):
    def fixture(self, root):
        rows = [dict(id="00000001", split="test", method="system", iou=.3, tp=1, fp=1, fn=0),
                dict(id="00000002", split="test", method="system", iou=.3, tp=0, fp=0, fn=2),
                dict(id="00000003", split="val", method="system", iou=.3, tp=1, fp=0, fn=0)]
        images = [dict(id=r["id"], split=r["split"], model="warped" if r["id"] == "00000002" else "aligned",
                       reason="saved_route", status="ok", predictions=[dict(class_id=1, score=.8)] * (r["tp"]+r["fp"])) for r in rows]
        result = {}
        for split in ("test", "val"):
            selected = [r for r in rows if r["split"] == split]
            metrics = aggregate(selected)
            result[split] = dict(images=len(selected), scores=dict(system={str(iou): dict(
                classification=metrics, per_class=[dict(class_name="short", **metrics)]) for iou in (.3, .5)}))
        summary = dict(confidence=.6, results=result)
        for name, data in (("summary.json", summary), ("routed_predictions.json", dict(images=images)),
                           ("per_image.json", rows + [dict(r, iou=.5) for r in rows])):
            (root / name).write_text(json.dumps(data), encoding="utf-8")

    def test_seven_questions_streaming_and_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            context = load_context(root, selected_ids=["00000001"])
            model = create_model()
            for key, question in QUESTIONS.items():
                if key == "image":
                    question = "이미지 00000002의 결과를 설명해줘"
                with self.subTest(key=key):
                    answer = model.answer(question, context)
                    self.assertEqual(''.join(model.stream(question, context)), answer)
                    self.assertIn("test", answer)
            self.assertEqual(context["metrics"]["fn"], 2)
            self.assertEqual(context["view"]["metrics"]["fn"], 0)
            self.assertIn("0.4000", model.answer(QUESTIONS["summary"], context))
            self.assertIn("00000002", model.answer(QUESTIONS["errors"], context))
            self.assertIn("50.0%", model.answer(QUESTIONS["routing"], context))
            self.assertIn("예비", model.answer("00000002 설명", context))
            self.assertIn("없습니다", model.answer("00000003 설명", context))
            self.assertIn("ID를 입력", model.answer(QUESTIONS["image"], context))
            self.assertIn("지원하는 질문", model.answer("내일 날씨", context))
            self.assertIn("확정할 수 없습니다", model.answer("왜 놓쳤어?", context))
            empty = load_context(root, selected_ids=[])
            self.assertIn("검색 결과가 없어", model.answer(QUESTIONS["filtered"], empty))
            with self.assertRaises(ValueError): load_context(root, selected_ids=["99999999"])
            self.assertEqual(load_context(root, split="val")["total_images"], 1)

    def test_ollama_selection_and_stream_without_network(self):
        with self.assertRaises(ValueError): create_model("unknown")
        model = create_model("ollama/example-model")
        context = dict(split="test", total_images=0, iou=.3, confidence=.6, metrics=aggregate([]), run="mock")
        data = (json.dumps(dict(message=dict(content="안녕"), done=False)) + "\n" +
                json.dumps(dict(message=dict(content="하세요"), done=True)) + "\n").encode()
        with patch("inspection_qa.model_factory.urlopen", return_value=io.BytesIO(data)) as request:
            self.assertEqual(''.join(model.stream("요약", context)), "안녕하세요")
            body = json.loads(request.call_args.args[0].data)
            self.assertEqual(body["model"], "example-model")
            self.assertTrue(body["stream"])
        with patch("inspection_qa.model_factory.urlopen", return_value=io.BytesIO(b"")):
            with self.assertRaises(RuntimeError): list(model.stream("요약", context))

    def test_all_defect_names_and_aliases(self):
        from inspection_qa.mock_model import DEFECT_ALIASES
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            context = load_context(root)
            context["per_class"] = [dict(class_name=name, tp=10, fp=1, fn=i+1,
                precision=.9, recall=.8, f1=.85) for i, name in enumerate(DEFECT_ALIASES)]
            model = create_model()
            for i, (name, aliases) in enumerate(DEFECT_ALIASES.items()):
                for alias in (name, *aliases):
                    with self.subTest(alias=alias):
                        answer = model.answer(f"{alias} 검출 성능이 어때", context)
                        self.assertIn(f"{name} 검출 성능", answer)
                        self.assertIn(f"미검출(FN) {i+1}개", answer)
            self.assertIn("pin-hole 검출 성능", model.answer("PIN HOLE 성능", context))
            self.assertIn("mousebite 검출 성능", model.answer("mouse_bite 성능", context))
            self.assertIn("지원하는 질문", model.answer("openai 설명", context))
            self.assertIn("한 종류", model.answer("open short 성능", context))
            with patch("inspection_qa.model_factory.urlopen", return_value=io.BytesIO(b'{"done": true}\n')) as request:
                list(create_model("ollama/example").stream("돌기 성능", context))
                body = json.loads(request.call_args.args[0].data)
                self.assertIn("spur 검출 성능", body["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()
