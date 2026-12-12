"""The fake verbs engine records protocol choice without requiring a NIC."""

import ctypes
import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from prime_rl.transports.r3p2p import transport
from prime_rl.transports.r3p2p.artifacts import ArtifactPeer, schedule


def test_mixed_hop_registers_once_per_fabric(monkeypatch):
    ports = itertools.count(10000)
    operations = []

    class Engine:
        def __init__(self, proto):
            self.proto = proto

        def get_rpc_port(self):
            return next(ports)

        def register_memory(self, address, size):
            return 0

        def unregister_memory(self, address):
            return 0

        def batch_transfer_sync_read(self, session, dst, src, sizes):
            operations.append((self.proto, session))
            for d, s, n in zip(dst, src, sizes, strict=True):
                ctypes.memmove(d, s, n)
            return 0

    monkeypatch.setattr(transport, "_engine", lambda ip, proto: Engine(proto))
    far = transport.Pool("far", "x", 16)
    relay = transport.Pool("relay", "y", 16, peer_protocols={"near": "rdma"})
    near = transport.Pool("near", "z", 16, "rdma")
    data = np.arange(16, dtype=np.uint8)
    key, src = far.keep(data)
    pin, dest = relay.keep(np.empty_like(data))
    relay.read_into(dest, [src])
    assert relay.used == 16 and relay.registration_bytes == dict(tcp=16, rdma=16)
    assert near.read([dest]) == data.tobytes()
    assert operations == [("tcp", src.session), ("rdma", dest.session["rdma"])]
    assert near.protocol_bytes == dict(rdma=16) and relay.protocol_bytes == dict(tcp=16)
    near_key, target = near.keep(np.empty_like(data))
    with pytest.raises(ValueError, match="does not expose rdma"):
        near.read_into(target, [src])
    near.release(near_key)
    relay.release(pin)
    far.release(key)
    assert not any(relay.registration_bytes.values())


def test_forced_protocol_scoped_to_engine_creation(monkeypatch):
    module = pytest.importorskip("mooncake.engine")
    seen = []

    class Engine:
        def get_local_topology(self):
            return '{"cpu:0":[["mlx5_0"],[]]}'

        def initialize(self, ip, mode, fabric, devices):
            seen.append((fabric, os.getenv("MC_FORCE_TCP"), os.getenv("MC_FORCE_HCA")))
            return 0

    monkeypatch.setattr(module, "TransferEngine", Engine)
    monkeypatch.setenv("MC_FORCE_TCP", "original")
    monkeypatch.setenv("MC_FORCE_HCA", "other")
    monkeypatch.setattr(transport, "Path", lambda name: Path(__file__).parent)
    with pytest.raises(RuntimeError, match="verbs device"):
        transport._engine("x", "rdma")
    monkeypatch.setattr(Path, "glob", lambda self, pattern: iter(["uverbs0"]))
    for fabric in ("rdma", "tcp"):
        transport._engine("x", fabric)
    assert seen == [("rdma", None, "1"), ("tcp", "1", None)]
    assert os.getenv("MC_FORCE_TCP") == "original" and os.getenv("MC_FORCE_HCA") == "other"


def test_incomplete_plan_rejected():
    cfg = dict(
        source="t",
        targets=["r"],
        ranks={r: dict(capacity=16) for r in "tr"},
        links=[],
        plan=dict(chunk_bytes=8, received_us={"r": 1}, transfers=[]),
        payload_bytes=16,
    )
    with pytest.raises(ValueError, match="incomplete"):
        list(schedule(cfg, 8))


@pytest.mark.parametrize("mode", ["broadcast", "binomial", "direct", "tree"])
def test_weight_bundle_over_tcp(tmp_path, mode):
    pytest.importorskip("mooncake.engine")
    folder = Path(__file__).resolve().parents[3] / "dev/setup/qwen36-r3-rdma"
    config = json.loads((folder / "weight-topology.json").read_text())["limited"]
    # Preserve the solved order, scale bytes down and force a second partial window.
    scale = 1 << 12
    if mode != "tree":
        plan = json.loads((folder / "weight-results.json").read_text())["limited"][mode]["best"]
        plan["chunk_bytes"] //= scale
        config["plan"] = plan
    config["payload_bytes"] //= scale
    for spec in config["ranks"].values():
        spec["capacity"] //= scale
        spec["occupied"] //= scale
    root = tmp_path / "trainer"
    root.mkdir()
    (root / ".finished").touch()
    (root / "dir").mkdir()
    (root / "dir" / "body").write_bytes(os.urandom(config["payload_bytes"] + 14333))
    (root / "trailer").write_bytes(b"end")

    def run(site):
        peer = ArtifactPeer(config, site, "127.0.0.1", tmp_path)
        try:
            size = peer.transfer("step_1", tmp_path / site)
            assert size == config["payload_bytes"] + 14336
            assert peer.pool.used == 0 and peer.peak <= peer.pool.capacity
        finally:
            peer.channels.close()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, config["ranks"]))
