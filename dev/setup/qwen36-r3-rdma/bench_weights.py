"""CPU integration test. Use one process per site with a fresh shared directory."""

import argparse
import hashlib
import json
import os
import socket
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from prime_rl.transports.r3p2p.artifacts import ArtifactPeer, wait, write
from prime_rl.transports.r3p2p.routing import Link


def run(site, control, case, strategy, local, repeats, shape):
    os.environ.update(
        PRL_LOCAL_DIR=str(local),
        PRL_TRANSFER_STATE=str(control),
        PRL_SYNC_RECEIPTS=str(local / "applied"),
        PRL_MODEL_SOURCE=str(local / "fixture"),
    )
    import mooncake_sync as sync

    experiment = Path(__file__).parent
    config = json.loads((experiment / "weight-topology.json").read_text())[case]
    if strategy != "tree":
        config["plan"] = json.loads((experiment / "weight-results.json").read_text())[case][strategy]["best"]
    ip = os.getenv("PRL_NODE_IP") or socket.gethostbyname(socket.gethostname())
    peer = ArtifactPeer(config, site, ip, control)
    if peer.source:
        fixture = local / "fixture"
        fixture.mkdir()
        (fixture / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "fixture.safetensors"}}))
        (fixture / "fixture.safetensors").write_bytes(os.urandom(100003))
    sync.BROADCAST.mkdir()
    sync.baseline(peer)
    links = {(e["src"], e["dst"]): Link(**e) for e in config["links"]}

    def delay(src, dst, size):
        # One receive port per rank, so there is at most one read on each link.
        time.sleep(links[src, dst].finish(0, 0, size)[1])

    # Stand in for the GPU-only decoder and version application.
    sync.verify_decoder = lambda phase: None

    def probe():
        data = np.arange(sync.PROBE_TOKENS * 320, dtype=np.uint8)
        sync.report("engine_r3_probe_source", tokens=sync.PROBE_TOKENS, route_sha256=hashlib.sha256(data).hexdigest())
        return data

    def apply(name):
        folder = sync.BROADCAST / name
        assert (folder / ".finished").exists()
        if name == "step_0":
            layout = sync.BROADCAST / "engine_layout"
            layout.mkdir()
            write(layout / "rank_0.json", dict(world_size=1, fp8={}))
            return ""
        part = folder / "delta" / "rank_0"
        assert part.stat().st_size == config["payload_bytes"] - 19
        assert int.from_bytes((folder / "delta" / "tail").read_bytes(), "little") == int(name[5:])
        if site == "slow":
            time.sleep(0.2)
            assert not (control / f"{name}.json").exists()
        return hashlib.sha256((folder / "delta" / "tail").read_bytes()).hexdigest()

    sync.live_routing_probe = probe
    sync.serve_version = apply

    def produce():
        import runpy

        import torch.distributed as dist

        from prime_rl.transports.r3p2p import artifacts

        # Load the actual sender without importing the package GPU kernel registry on CPU.
        sender_path = Path(artifacts.__file__).parents[1] / "weights" / "base.py"
        WeightSender = runpy.run_path(str(sender_path))["WeightSender"]

        class FixtureSender(WeightSender):
            acknowledged = False

            def _broadcast(self, model, step, step_dir):
                if step:
                    folder = step_dir / "delta"
                    folder.mkdir()
                    with (folder / "rank_0").open("wb") as stream:
                        stream.truncate(config["payload_bytes"] - 19)
                        stream.write(b"first")
                        stream.seek(-4, 2)
                        stream.write(b"last")
                    (folder / "tail").write_bytes(step.to_bytes(19, "little"))
                else:
                    (step_dir / "metadata").write_bytes(b"v0")

        dist.init_process_group("gloo", init_method=(local / "store").as_uri(), rank=0, world_size=1)
        try:
            sender = FixtureSender(local, 300)
            for step in range(repeats + 1):
                sender.broadcast(None, step)
                assert all((control / f"step_{step}" / f"applied-{rank}").exists() for rank in peer.targets)
        finally:
            dist.destroy_process_group()

    with ThreadPoolExecutor(1) as producer:
        job = producer.submit(produce) if peer.source else None
        if job is not None:
            while not (sync.BROADCAST / "step_0" / ".finished").exists():
                if job.done():
                    job.result()
                time.sleep(0.05)
        sync.publish_version(peer, 0)
        before = dict(peer.pool.bytes)
        if shape:
            peer.pool.before_read = delay
        seconds = []
        for step in range(1, repeats + 1):
            start = time.monotonic()
            sync.publish_version(peer, step)
            seconds.append(time.monotonic() - start)
        if job:
            job.result()
    peer.channels.close()
    assert peer.pool.used == 0 and not any(peer.pool.registration_bytes.values())
    reads = {s: n - before.get(s, 0) for s, n in peer.pool.bytes.items()}
    assert sum(reads.values()) == (0 if peer.source else config["payload_bytes"] * repeats)
    write(
        control / f"{site}.result",
        dict(seconds=seconds, shape=shape, read_bytes=reads, peak_bytes=peer.peak, live=peer.pool.used),
    )
    if peer.source:
        for rank in peer.targets:
            wait(control / f"{rank}.result", 120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("site")
    parser.add_argument("control", type=Path)
    parser.add_argument("--case", default="limited")
    parser.add_argument("--strategy", choices=["tree", "broadcast", "binomial", "direct"], default="broadcast")
    parser.add_argument("--shape", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with tempfile.TemporaryDirectory(dir="/tmp") as local:
        try:
            run(args.site, args.control, args.case, args.strategy, Path(local), args.repeats, args.shape)
        except Exception as error:
            write(args.control / f"{args.site}.failed", dict(kind=type(error).__name__, message=str(error)[:200]))
            raise
