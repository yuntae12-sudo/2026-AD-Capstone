"""Read-only SAC run status shared by terminal and web views (standard library)."""
import json
from pathlib import Path

SCOPES = {"MATCHED_CONTINUATION_1000_TO_10000_OWN_REFRESH", "MANUAL_REFRESH_CONTINUATION"}

def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        # Reports may be observed between writes. Never modify or restart jobs.
        return {}


def latest_update(path):
    try:
        with Path(path).open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 16384))
            complete = stream.read().split(b"\n")[:-1]
    except FileNotFoundError:
        return 0
    for line in reversed(complete):
        try:
            return int(json.loads(line).get("update", 0))
        except (ValueError, UnicodeError):
            continue
    return 0


def live(job):
    if not job.get("pid") or not job.get("start_ticks"):
        return False
    try:
        fields = Path(f'/proc/{int(job["pid"])}/stat').read_text().split(") ", 1)[1].split()
        return fields[0] != "Z" and fields[19] == str(job["start_ticks"])
    except (FileNotFoundError, ProcessLookupError):
        return False
