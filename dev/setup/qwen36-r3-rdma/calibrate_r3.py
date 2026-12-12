"""Measure unshaped CPU Mooncake reads, reusing registered host buffers."""

import argparse
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from prime_rl.transports.r3p2p.transport import Pool, Region

SITES = ("local", "fast", "slow", "train")
MIB = 1 << 20


def write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def wait(path):
    deadline = time.monotonic() + 900
    while not path.exists():
        if time.monotonic() > deadline or list(path.parent.glob("*.failed")):
            raise TimeoutError(path)
        time.sleep(0.1)
    return json.loads(path.read_text())


def run(folder, site, volume, shaped):
    ip = socket.gethostbyname(socket.gethostname())
    # Separate engines allow independent TCP workers in Mooncake 0.3.7.
    probe = socket.socket()
    write(
        folder / f"{site}.socket",
        dict(
            rcv=probe.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF),
            snd=probe.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF),
            nodelay=probe.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY),
        ),
    )
    probe.close()
    engines = [Pool(site, ip, 1024 * MIB) for _ in range(8)]
    buffers = [np.full(32 * MIB, i + 1, dtype=np.uint8) for i in range(32)]
    regions = [e.keep(b) for e in engines for b in buffers]
    write(folder / f"{site}.peer", [asdict(r) for _, r in regions])
    stats = Path("/sys/class/net") / os.getenv("R3_INTERFACE", "eth0") / "statistics/rx_bytes"
    if site == "train":
        peers = {s: [Region(**v) for v in wait(folder / f"{s}.peer")] for s in SITES[:3]}
        results = []

        def bench(src, lanes, workers, mb, amount):
            def read(i):
                idx = (i % workers) * 32 + i
                engine = engines[i % workers]
                remote = peers[src][idx].slice(0, mb * MIB)
                local = regions[idx][1].slice(0, remote.size)
                for _ in range(count):
                    engine.read_into(local, [remote])

            count = max(1, amount // (mb * lanes))
            with ThreadPoolExecutor(lanes) as threads:
                rx = int(stats.read_text())
                t = time.perf_counter()
                list(threads.map(read, range(lanes)))
                elapsed = time.perf_counter() - t
                rx = int(stats.read_text()) - rx
            for i in range(lanes):
                assert np.all(buffers[i][: mb * MIB] == i + 1)
            return round(count * mb * lanes / elapsed, 1), round(rx * 8 / elapsed / 1e9, 2)

        for src in peers:
            bench(src, 4, 4, 8, 128)
        cases = [
            (1, 1, 20),
            (4, 1, 20),
            (4, 4, 20),
            (8, 4, 4),
            (8, 4, 20),
            (16, 4, 20),
            (8, 4, 32),
            (8, 8, 20),
            (16, 8, 20),
            (32, 8, 20),
            (16, 8, 32),
        ]
        if shaped:
            from bench_r3 import Shaper

            shaper = Shaper()
            for engine in engines:
                engine.before_read = shaper
            cases = [(16, 8, 20)]
        for lanes, workers, mb in cases:
            for src in peers:
                for buf in buffers:
                    buf[0] = 0
                rate, rx = bench(src, lanes, workers, mb, volume)
                results.append(dict(src=src, lanes=lanes, engines=workers, mib=mb, mib_s=rate, rx_gbps=rx))
                write(folder / "rates.json", results)
        write(folder / "done", True)
    wait(folder / "done")
    for i, (key, _) in enumerate(regions):
        engines[i // 32].release(key)
    write(folder / f"{site}.exit", True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("site", choices=SITES)
    parser.add_argument("--volume", type=int, default=1024)
    parser.add_argument("--shaped", action="store_true")
    args = parser.parse_args()
    try:
        run(args.folder, args.site, args.volume, args.shaped)
    except BaseException as e:
        write(args.folder / f"{args.site}.failed", dict(error=str(e)[:250]))
        raise
