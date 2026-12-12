"""Exercise the two-host recipe's final verifier with small local receipts."""

import json
import runpy
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest


def test_policy_receipts(tmp_path, monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"version":2}')

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    script = Path(__file__).resolve().parents[3] / "dev/setup/qwen36-r3-rdma/verify_final_policy.py"
    relay, output = tmp_path / "relay", tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [str(script), "127.0.0.1", str(server.server_port), "1", str(relay), str(output)])
    monkeypatch.setenv("PRL_TARGET_STEPS", "2")
    monkeypatch.delenv("PRL_POLICY_ORIGIN", raising=False)
    weights = [
        dict(event="weight_version_rdma", version=f"step_{i}", expert_sha256="0" * 64, bytes=16) for i in range(3)
    ]
    (tmp_path / "sync-batches.jsonl").write_text(
        "".join(
            json.dumps(
                dict(step=i, engines=[i - 1] * 8, token_version=i - 1, samples=32, inflight=0, labeled_tokens=32)
            )
            + "\n"
            for i in (1, 2)
        )
    )
    row = dict(sha256="a" * 64, shape=[7, 40, 8], r3_bytes=2240, dtype="uint8")
    directory = tmp_path / "r3-receipts"
    directory.mkdir()
    for step in (1, 2):
        for rank in range(8):
            record = dict(step=step, rank=rank, cp=4, cp_rank=rank % 4, rows=[row])
            (directory / f"step-{step}-rank-{rank}.json").write_text(json.dumps(record))
    try:
        for enabled in (False, True):
            monkeypatch.setenv("PRL_R3_CONFIG", "config" if enabled else "")
            events = weights if enabled else [*weights, dict(event="sample_rdma", **row)]
            relay.write_text("".join(json.dumps(item) + "\n" for item in events))
            runpy.run_path(str(script))
            result = json.loads(output.read_text())
            assert result["route_bytes"] == 2240 * (16 if enabled else 1)
            assert result["rank_reads" if enabled else "sample_transfers"] == (16 if enabled else 1)
        (directory / "step-2-rank-7.json").unlink()
        with pytest.raises(FileNotFoundError, match="step-2-rank-7"):
            runpy.run_path(str(script))
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
