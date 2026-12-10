import json
from pathlib import Path
import sys
import os
import signal
import subprocess
import time
import threading
from functools import partial
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen, Request

import pytest

import scripts.web.sac_dashboard_data as data
from scripts.web.serve_sac_dashboard import Handler


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def test_missing_evaluation_is_not_zero_success():
    assert data.summarize([])["success_rate"] is None
    assert data.summarize([])["collision_rate"] is None


def test_rates_use_tick_denominators_and_episode_reward():
    rows = [dict(scene_id="same", ticks=10, rejected=5, braking=4, stationary=2,
                 outcome="COLLISION", return_training=-20),
            dict(scene_id="same", ticks=30, rejected=3, braking=0, stationary=0,
                 outcome="ROUTE_GOAL", return_training=10)]
    s = data.summarize(rows)
    assert s["scenes"] == 1 and s["episodes"] == 2
    assert s["rejected"] == .2 and s["braking"] == .1
    assert s["success_rate"] == .5 and s["mean_return"] == -5


def test_curve_handles_partial_writes_and_nonfinite(tmp_path):
    path = tmp_path / "updates.jsonl"
    path.write_text('{"update":1,"alpha":0.1}\n{"update":2,"alpha":NaN}\n{"update":3')
    c = data.curve(path, limit=1)
    assert c["rows"] == 2 and c["points"] == [dict(update=2, alpha=.1, actor_loss=None,
        q1_loss=None, q2_loss=None, actor_q1_abs_max=None, target_abs_max=None)]


def test_inside_rejects_symlink_escape(tmp_path):
    root = tmp_path / "outputs"
    root.mkdir()
    (root / "escape").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        data.inside(root / "escape/private.json", root)


def fan_fixture(tmp_path):
    root = tmp_path / "run"
    model = root / "control"
    write(model / "report.json", dict(arms=dict(online=dict(learner_sha256="known-model"))))
    gif = tmp_path / "fan/comparison.gif"
    gif.parent.mkdir(parents=True)
    gif.write_bytes(b"GIF89a")
    manifest = dict(scope="SAVED_SEVEN_FAN_VISUALIZATION", parent_experiment="run",
                    source_model="run/control", source_learner_sha256="known-model",
                    artifacts=[dict(path="fan/comparison.gif", title="7 candidates")])
    write(tmp_path / "fan/fan-media.json", manifest)
    return root, dict(models=dict(control=str(model))), manifest


def test_fan_media_is_labeled_and_bound_to_its_parent_model(tmp_path):
    root, decision, manifest = fan_fixture(tmp_path)
    rows = data.fan_media(root, tmp_path, decision)
    assert len(rows) == 1 and rows[0]["period"] == "fan"
    manifest["source_learner_sha256"] = "other-model"
    write(tmp_path / "fan/fan-media.json", manifest)
    assert data.fan_media(root, tmp_path, decision) == []


def test_fan_media_never_attaches_to_a_different_experiment(tmp_path):
    root, decision, manifest = fan_fixture(tmp_path)
    manifest["parent_experiment"] = "different-run"
    write(tmp_path / "fan/fan-media.json", manifest)
    assert data.fan_media(root, tmp_path, decision) == []


def test_latest_diagnostic_can_lead_without_removing_earlier_gifs(tmp_path):
    root, decision, manifest = fan_fixture(tmp_path)
    (tmp_path / "fan/latest.gif").write_bytes(b"GIF89a")
    (tmp_path / "fan/reasons.png").write_bytes(b"PNG")
    manifest["artifacts"].append(dict(path="fan/latest.gif", title="Latest reverse recheck",
                                       priority=10, note="Hybrid; collisions remain", analysis_path="fan/reasons.png"))
    write(tmp_path / "fan/fan-media.json", manifest)
    rows = data.fan_media(root, tmp_path, decision)
    assert [r["path"] for r in rows] == ["fan/latest.gif", "fan/comparison.gif"]
    assert rows[0]["note"] == "Hybrid; collisions remain"
    assert rows[0]["analysis_path"] == "fan/reasons.png"


def test_fan_media_rejects_symlink_escape(tmp_path):
    root, decision, manifest = fan_fixture(tmp_path)
    outside = tmp_path.parent / (tmp_path.name + "-outside.gif")
    outside.write_bytes(b"GIF89a")
    (tmp_path / "fan/escape.gif").symlink_to(outside)
    manifest["artifacts"] = [dict(path="fan/escape.gif")]
    write(tmp_path / "fan/fan-media.json", manifest)
    assert data.fan_media(root, tmp_path, decision) == []


def test_snapshot_displays_current_and_reused_separately(tmp_path):
    root = tmp_path / "run"
    model = root / "candidate120"
    write(root / "decision.json", dict(scope="MANUAL_REFRESH_CONTINUATION", seed=0,
          active_arms=["candidate"], total_updates_per_arm=120, inherited_updates_per_arm=100,
          models={"candidate": str(model)}, cohorts={"candidate": [str(root / "candidate-validation")]},
          all_validation_pairs=[["scene", "fixed_keep"]]))
    write(model / "report.json", dict(status="RUNNING", updates=110))
    (model / "updates.jsonl").write_text('{"update":111}\n{"update":112')
    d = data.snapshot(root, tmp_path)
    assert d["total_extra"] == 11 and d["total_target"] == 20
    assert d["evaluations"][0]["state"] == "PARTIAL / WAITING"
    assert d["evaluations"][0]["summary"]["success_rate"] is None




















def test_http_is_read_only_and_restricts_files(tmp_path):
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "secret.json").write_text('{"private":true}')
    (outputs / "model.msgpack").write_bytes(b"weights")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, outputs=outputs))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        assert json.load(urlopen(base + "/api/runs")) == {"runs": []}
        for suffix in ["/media?path=../secret.json", "/media?path=model.msgpack", "/api/run?id=../../x"]:
            with pytest.raises(HTTPError) as error:
                urlopen(base + suffix)
            assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + "/api/run", data=b"{}", method="POST"))
        assert error.value.code == 501
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_closed_browser_connection_does_not_retry_error_response(tmp_path):
    handler = Handler.__new__(Handler)
    handler.path = "/api/runs"
    handler.outputs = tmp_path
    writes = []
    def disconnected(*args):
        writes.append(args)
        raise BrokenPipeError("browser closed")
    handler.respond = disconnected
    handler.do_GET()
    assert len(writes) == 1
