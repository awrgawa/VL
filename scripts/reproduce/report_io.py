"""Write a complete result or progress file before replacing the previous copy."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        file.write(text)
    Path(file.name).replace(path)


def write_report(path, report):
    write_text(path, json.dumps(report, indent=2, allow_nan=False) + "\n")
