"""Four CPU roles on four hosts. Shared directory holds metadata only."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import random
import socket
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import msgspec
import numpy as np

from prime_rl.orchestrator.trajectories import BranchSample
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.trainer.rl.planner import prepare_batch
from prime_rl.transports.batch.types import SampleRef, StepBatch
from prime_rl.transports.payload import PayloadServer, encode_sample, materialize_micro_batches
from prime_rl.transports.r3p2p.routing import Link, Router
from prime_rl.transports.r3p2p.runtime import Reader
from prime_rl.transports.r3p2p.transport import Pool, relay
from prime_rl.utils.cp import shard_for_cp

SITES = ("local", "fast", "slow", "train")
# One-way propagation delay in ms, aggregate payload rate in MiB/s.
LINKS = [
    Link("local", "train", 0.15, 3900),
    Link("fast", "train", 2, 1024),
    Link("slow", "train", 12, 128),
    Link("slow", "local", 4, 1100),
    Link("slow", "fast", 2, 1550),
]


class Shaper:
    """One aggregate serialization queue per directed link, shared across reader threads."""

    def __init__(self, shared=None):
        self.router = Router(LINKS)
        self.shared = shared

    def __call__(self, src, dst, size):
        edge = self.router.edges[src][dst]
        if self.shared is not None:
            # One aggregate budget across all rank processes, never a budget per rank.
            index = LINKS.index(edge)
            with self.shared.get_lock():
                free, eta = edge.finish(time.monotonic(), self.shared[index], size)
                self.shared[index] = free
            time.sleep(max(0, eta - time.monotonic()))
            return
        with self.router.lock:
            now = time.monotonic()
            free, eta = edge.finish(now, self.router.available.get((src, dst), now), size)
            self.router.available[src, dst] = free
        time.sleep(max(0, eta - time.monotonic()))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def wait(path):
    deadline = time.monotonic() + 7200
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        if list(path.parent.glob("*.failed")):
            raise RuntimeError("peer failed")
        time.sleep(0.05)
    return json.loads(path.read_text())


CP = 4
DP = 2


def sample(i, n):
    # Synthetic routes with eight distinct expert IDs per token and layer.
    rng = np.random.default_rng(4085 + i)
    offsets = rng.integers(0, 256, (n, 40, 1), dtype=np.uint8)
    routes = offsets + np.arange(8, dtype=np.uint8)
    flags = np.ones(n, dtype=np.bool_)
    branch = SimpleNamespace(routed_experts=routes, sampler_support=None)
    record = BranchSample(
        branch,
        np.arange(n, dtype=np.int32),
        flags,
        flags,
        np.zeros(n, np.float32),
        np.zeros(n, np.int32),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    return encode_sample(record), [digest(x) for x in np.split(routes, 2 * CP)]


def produce(args, server, start):
    folder, site = args.folder, args.site
    jobs = [(t, i) for i, t in enumerate(args.schedule) if i % 3 == SITES.index(site)]

    def put(t, i):
        begin = time.time()
        (body, summary), checks = sample(i, args.tokens)
        key = f"sample-{i}"
        ready = time.time()
        server.put(key, msgspec.msgpack.encode(body))
        end = time.time()
        ref = SampleRef(
            server.url,
            key,
            args.tokens,
            "math",
            key,
            0,
            1.0,
            advantage=1.0,
            policy_start=0,
            fields=summary["fields"],
            routed_shape=summary["routed_shape"],
            routed_dtype=summary["routed_dtype"],
        )
        write(
            folder / f"s{i}.json",
            dict(ref=msgspec.to_builtins(ref), checks=checks, scheduled=t, begin=begin, ready=ready, end=end),
        )
        return key

    with cf.ThreadPoolExecutor(4) as executor:
        futures = []
        for t, i in sorted(jobs):
            time.sleep(max(0, start + t - time.time()))
            futures.append(executor.submit(put, t, i))
        keys = [f.result() for f in futures]
    write(folder / f"{site}.ready", len(keys))
    wait(folder / "done")
    for key in keys:
        server.delete(key)
    server.http.shutdown()


def run_rank(args, pool, records, mode, dp, rank, lane, items):
    folder = args.folder
    full = mode in ("full", "placed-full", "root")
    reader = Reader(
        pool,
        0 if full else rank,
        1 if full else CP,
        order="zigzag" if mode == "zigzag" else "packed",
        placement="placed" if mode in ("routed", "zigzag", "placed-full") else "source",
    )
    elapsed = []
    with cf.ThreadPoolExecutor(1) as fetcher:
        for item in items:
            ts = time.monotonic()
            result = materialize_micro_batches([item], fetcher, reader)
            assert not result.failed and not result.unbuildable
            tensor = DataLoader._micro_batch_to_tensor(None, result.micro_batches[0])["routed_experts"]
            ref = item.samples[0]
            for r in range(CP) if mode == "root" else [rank]:
                local = shard_for_cp(tensor, r, CP) if full else tensor
                assert tuple(local.shape) == (1, args.tokens // CP, 40, 8)
                pair = (r, 2 * CP - 1 - r) if mode == "zigzag" else (2 * r, 2 * r + 1)
                for chunk, j in zip(local.chunk(2, dim=1), pair, strict=True):
                    if digest(chunk.numpy()) != records[ref.id]["checks"][j]:
                        raise ValueError(f"bad data on dp={dp} cp={r} {ref.id} chunk={j}")
                elapsed.append(time.monotonic() - ts)
            del result, tensor, local, chunk
            if not args.overlap and (len(elapsed) % 16 == 0 or len(elapsed) == len(items)):
                write(folder / f"{mode}-{dp}-{rank}-{lane}.progress", len(elapsed))
    return elapsed


def init_rank(args, shared, ready):
    global rank_pool, rank_barrier
    rank_barrier = ready
    ip = socket.gethostbyname(socket.gethostname())
    rank_pool = Pool(
        "train",
        ip,
        4 << 30,
        args.protocol,
        Shaper(shared),
        engines=max(1, args.engines // (DP * CP)),
        cache_bytes=768 << 20,
    )


def warm_rank(_):
    rank_barrier.wait(timeout=180)
    return os.getpid()


def read_process(args, records, mode, dp, rank, items):
    before = Counter(rank_pool.bytes)
    with cf.ThreadPoolExecutor(args.inflight) as executor:
        jobs = [
            executor.submit(run_rank, args, rank_pool, records, mode, dp, rank, lane, items[lane :: args.inflight])
            for lane in range(min(args.inflight, len(items)))
        ]
        times = [t for job in jobs for t in job.result()]
    counts = Counter(rank_pool.bytes) - before
    rank_pool.drain()
    assert not rank_pool.used
    return times, counts, os.getpid()


def consume(args, pool, start):
    folder = args.folder
    if not args.overlap:
        for site in SITES[:3]:
            wait(folder / f"{site}.ready")
    ids = sorted(range(args.samples), key=args.schedule.__getitem__)
    if not args.overlap:
        random.Random(42).shuffle(ids)
    records = {}

    def load(i):
        d = wait(folder / f"s{i}.json")
        ref = msgspec.convert(d["ref"], type=SampleRef)
        records[ref.id] = d
        return ref

    def plan(refs):
        batch = StepBatch(samples=refs, trained_version=0, min_version=0)
        plans = prepare_batch(
            batch.samples,
            args.tokens,
            DP,
            sum,
            trained_version=batch.trained_version,
            min_version=batch.min_version,
            pad_to_multiple_of=2 * CP,
        )
        if sorted(p.samples[0].id for group in plans for p in group) != sorted(r.id for r in refs):
            raise ValueError("unexpected dummy or duplicate samples")
        return plans

    if not args.overlap:
        plans = plan([load(i) for i in ids])

    processes = None
    if args.rank_processes:
        ctx = mp.get_context("spawn")
        shared = ctx.Array("d", len(LINKS))
        processes = cf.ProcessPoolExecutor(
            DP * CP, mp_context=ctx, initializer=init_rank, initargs=(args, shared, ctx.Barrier(DP * CP))
        )
        assert len(set(processes.map(warm_rank, range(DP * CP)))) == DP * CP

    def measure(mode):
        before = Counter(pool.bytes)
        rx_path = Path("/sys/class/net") / os.getenv("R3_INTERFACE", "eth0") / "statistics/rx_bytes"
        rx_start = int(rx_path.read_text())
        begin = time.monotonic()
        wall = time.time()

        def submit(executor, groups):
            return [
                executor.submit(run_rank, args, pool, records, mode, dp, r, lane, g[lane :: args.inflight])
                for dp, g in enumerate(groups)
                for r in range(1 if mode == "root" else CP)
                for lane in range(min(len(g), args.inflight))
            ]

        if processes:
            jobs = [
                processes.submit(read_process, args, records, mode, dp, r, g)
                for dp, g in enumerate(plans)
                for r in range(1 if mode == "root" else CP)
            ]
            results = [job.result() for job in jobs]
            assert len({pid for _, _, pid in results}) == len(jobs)
            times = [t for ts, _, _ in results for t in ts]
            counts = sum((c for _, c, _ in results), Counter())
            for site, size in counts.items():
                pool.bytes[site] += size
        else:
            with cf.ThreadPoolExecutor(DP * CP * args.inflight) as executor:
                if args.overlap:
                    jobs = []
                    for i in range(0, len(ids), DP):
                        jobs.extend(submit(executor, plan([load(j) for j in ids[i : i + DP]])))
                else:
                    jobs = submit(executor, plans)
                times = [t for j in jobs for t in j.result()]
            counts = Counter(pool.bytes) - before
        seconds = time.monotonic() - begin
        expected = args.samples * args.tokens * 320
        assert sum(counts.values()) == expected * (CP if mode in ("full", "placed-full") else 1)
        assert len(times) == args.samples * CP
        result = dict(
            mode=mode,
            rx_bytes=int(rx_path.read_text()) - rx_start,
            seconds=seconds,
            read_bytes=dict(counts),
            verified=len(times) * 2,
            gib_s=expected / (2**30 * seconds),
            start=wall,
            finish=time.time(),
            request_ms=(np.percentile(times, [50, 95, 99]) * 1000).tolist(),
        )
        write(folder / f"{mode}.json", result)
        print(result, flush=True)

    for mode in ["routed"] if args.overlap else args.modes:
        measure(mode)
    if processes:
        processes.shutdown()
    values = list(records.values())
    write(
        folder / "summary.json",
        dict(
            start=start,
            samples=len(values),
            tokens=args.tokens,
            cp=CP,
            dp=DP,
            pp=1,
            rank_processes=args.rank_processes,
            scheduled_window=args.window,
            first_write=min(d["begin"] for d in values) - start,
            last_write=max(d["begin"] for d in values) - start,
            last_commit=max(d["end"] for d in values) - start,
            put_ms=(np.percentile([d["end"] - d["ready"] for d in values], [50, 95, 99]) * 1000).tolist(),
        ),
    )
    write(folder / "done", True)


def main(args):
    folder, site = args.folder, args.site
    if args.samples < 4 or args.samples % DP or args.tokens % (2 * CP):
        raise ValueError("need even sample count and sequence length divisible by 2*CP")
    rng = random.Random(42)
    args.schedule = [rng.random() * args.window for _ in range(args.samples)]
    ip = socket.gethostbyname(socket.gethostname())
    secret = (folder / "secret").read_bytes()
    if site == "train":
        pool = Pool(site, ip, 64 << 30, args.protocol, Shaper(), engines=args.engines, cache_bytes=6 << 30)
        server = None
    else:
        cfg = dict(
            site=site,
            target="train",
            capacity_mib=65536,
            engines=args.engines,
            cp=CP,
            protocol=args.protocol,
            links=list(map(asdict, LINKS)),
            secret_file=str(folder / "secret"),
            peers={"local": None, "fast": None},
        )
        config_path = folder / f"{site}.cfg"
        write(config_path, cfg)
        os.environ["PRL_R3_CONFIG"] = str(config_path)
        server = PayloadServer(ip)
        pool = server.r3.publisher.pool
        pool.before_read = Shaper()
    service = relay((ip, 0), pool, secret)
    write(folder / f"{site}.peer", service.server_address)
    peers = {s: wait(folder / f"{s}.peer") for s in SITES}
    if server:
        server.r3.publisher.peers = peers
    if site == "train":
        write(folder / "start", time.time() + 1)
    start = wait(folder / "start")
    if site == "train":
        consume(args, pool, start)
    else:
        produce(args, server, start)
    write(folder / f"{site}.released", True)
    for s in SITES:
        wait(folder / f"{s}.released")
    service.shutdown()
    pool.drain()
    assert not pool.live and not pool.used
    write(folder / f"{site}.exit", dict(bytes=dict(pool.bytes), live=pool.used))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("site", choices=SITES)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--tokens", type=int, default=524288)
    parser.add_argument("--window", type=float, default=150)
    parser.add_argument("--engines", type=int, default=8)
    parser.add_argument("--inflight", type=int, default=2)
    parser.add_argument("--protocol", choices=["tcp", "rdma"], default="tcp")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["routed", "direct", "placed-full", "root"],
        choices=["routed", "direct", "root", "full", "zigzag", "placed-full"],
    )
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument(
        "--rank-processes", action="store_true", help="one CPU process per rank after the write barrier"
    )
    args = parser.parse_args()
    if args.rank_processes and (args.overlap or args.engines % (DP * CP)):
        parser.error("--rank-processes requires a write barrier and a multiple of 8 engines")
    if min(args.inflight, args.engines, args.tokens) <= 0 or args.window < 0:
        parser.error("invalid concurrency, token count or window")
    try:
        main(args)
    except BaseException as e:
        write(args.folder / f"{args.site}.failed", dict(type=type(e).__name__, error=str(e)[:250]))
        raise
