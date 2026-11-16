"""실행별 결과 폴더 생성과 가장 최근 완료 결과 선택."""

from datetime import datetime, timedelta, timezone
from itertools import count
from pathlib import Path
import re


KST = timezone(timedelta(hours=9))
RUN_SUFFIX = re.compile(r"\d{8}_\d{6}_\d{6}(?:_\d{6})?")


def create_run_directory(base):
    base = Path(base)
    started = datetime.now(KST)
    name = f"{base.name}_{started:%Y%m%d_%H%M%S_%f}"
    base.parent.mkdir(parents=True, exist_ok=True)
    for index in count():
        suffix = f"_{index:06d}" if index else ""
        directory = base.with_name(name + suffix)
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory, started.isoformat()


def latest_run(base):
    base = Path(base)
    prefix = base.name + "_"
    runs = [p for p in base.parent.glob("*")
            if p.name.startswith(prefix) and RUN_SUFFIX.fullmatch(p.name[len(prefix):])
            and (p / "summary.json").is_file()]
    if runs:
        return max(runs, key=lambda p: p.name)
    if (base / "summary.json").is_file():
        return base
    raise FileNotFoundError(f"완료된 검사 결과가 없습니다. {base}")
