"""프로젝트 루트에서 python -m tools.inspection_qa.cli --question '현재 검사 결과를 요약해줘'"""

import argparse
from pathlib import Path

from . import create_model, load_context, QUESTIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="생략하면 최신 완료 YOLO 시스템 평가")
    parser.add_argument("--model", default="mock")
    parser.add_argument("--question", required=True)
    parser.add_argument("--question-id", choices=QUESTIONS)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--iou", type=float, choices=(.3, .5), default=.3)
    parser.add_argument("--selected-ids", nargs="*", help="생략하면 전체, 값 없이 지정하면 조회 0건")
    args = parser.parse_args()
    try:
        run = args.run
        if run is None:
            root = Path(__file__).resolve().parents[2] / "outputs/yolo_resplit_experiment"
            runs = sorted(p.parent for p in root.glob("system_*/summary.json") if (p.parent / "per_image.json").is_file())
            if not runs:
                raise ValueError("저장된 시스템 평가가 없습니다")
            run = runs[-1]
        context = load_context(run, args.split, args.iou, args.selected_ids)
        for chunk in create_model(args.model).stream(args.question, context, args.question_id):
            print(chunk, end="", flush=True)
        print()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
