"""JSON files and JSONL event output."""

from pathlib import Path
import json


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value, *, ensure_ascii=False, create_parents=True):
    path = Path(path)
    if create_parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=ensure_ascii, allow_nan=False) + '\n')
    temporary.replace(path)


def json_line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    stream.flush()
