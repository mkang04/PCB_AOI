"""실행: python -m streamlit run streamlit_app.py"""

import importlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def main():
    importlib.import_module("tools.5-5_yolo_inspection").show(PROJECT_ROOT)


if __name__ == "__main__":
    main()
