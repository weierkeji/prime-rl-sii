"""Mooncake P2P pools. Control RPCs carry only descriptors, never route tensors."""

from __future__ import annotations

import hashlib
import hmac
import itertools
import json
import secrets
import socket
import socketserver
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Region:
    site: str
    session: str
    address: int
    size: int

    def slice(self, offset, size):
        if offset < 0 or size <= 0 or offset + size > self.size:
            raise ValueError("span outside registered region")
        return Region(self.site, self.session, self.address + offset, size)


class Pool:
    """Keep immutable source/staging buffers registered until all consumers acknowledge."""

    def __init__(self, site, ip, capacity, protocol="tcp", before_read=None, engines=1, cache_bytes=0):
        from mooncake.engine import TransferEngine

        if engines < 1 or not 0 <= cache_bytes < capacity:
            raise ValueError("invalid pool limits")
        self.engines = {}
        for _ in range(engines):
            engine = TransferEngine()
            if engine.initialize(ip, "P2PHANDSHAKE", protocol, "") != 0:
                raise RuntimeError(f"Mooncake {protocol} initialization failed")
            self.engines[f"{ip}:{engine.get_rpc_port()}"] = engine
        if len(self.engines) != engines:
            raise RuntimeError("duplicate transfer endpoint")
        self.sessions = itertools.cycle(self.engines)
        self.owners = {}
        self.cache_limit = cache_bytes
        self.cached = 0
        self.free = defaultdict(list)
        self.site, self.capacity = site, capacity
        self.before_read = before_read
        self.lock = threading.Lock()
        self.live = {}
        self.used = 0
        self.bytes = defaultdict(int)

    def keep(self, data):
        if not data.flags.c_contiguous or not data.nbytes or data.dtype.hasobject:
            raise ValueError("need nonempty flat numeric storage")
        with self.lock:
            session = next(self.sessions)
            region = Region(self.site, session, data.ctypes.data, data.nbytes)
            if self.used - self.cached + region.size > self.capacity:
                raise BufferError("pool capacity exceeded")
            while self.used + region.size > self.capacity:
                size = next(iter(self.free))
                group = self.free[size]
                self._release(group[-1][0])
                group.pop()
                self.cached -= size
                if not group:
                    del self.free[size]
            if self.engines[session].register_memory(region.address, region.size) != 0:
                raise RuntimeError("Mooncake registration failed")
            key = secrets.token_hex(16)
            self.owners[key] = session
            self.live[key] = data
            self.used += region.size
        return key, region

    def release(self, key):
        with self.lock:
            self._release(key)

    def _release(self, key):
        data = self.live[key]
        if self.engines[self.owners[key]].unregister_memory(data.ctypes.data) != 0:
            raise RuntimeError("Mooncake unregister failed")
        self.used -= data.nbytes
        del self.live[key], self.owners[key]

    def read_into(self, target, sources):
        if any(s.size <= 0 or s.address <= 0 for s in sources):
            raise ValueError("invalid read descriptor")
        if target.session not in self.engines or sum(s.size for s in sources) != target.size:
            raise ValueError("incorrect read target")
        groups = defaultdict(list)
        cursor = target.address
        for s in sources:
            groups[s.site, s.session].append((cursor, s.address, s.size))
            cursor += s.size
        for (site, session), ops in groups.items():
            local, remote, sizes = map(list, zip(*ops))
            n = sum(sizes)
            if self.before_read:
                self.before_read(site, self.site, n)
            rc = self.engines[target.session].batch_transfer_sync_read(session, local, remote, sizes)
            if rc != 0:
                # Do not reuse either buffer after an ambiguous transport failure.
                raise RuntimeError(f"Mooncake READ failed ({rc})")
            with self.lock:
                self.bytes[site] += n

    def read(self, sources):
        total = sum(s.size for s in sources)
        if not 0 < total <= self.capacity:
            raise BufferError("invalid read size")
        with self.lock:
            cached = self.free[total].pop() if self.free.get(total) else None
            if cached:
                self.cached -= total
                if not self.free[total]:
                    del self.free[total]
        key, target = cached or self.keep(np.empty(total, dtype=np.uint8))
        self.read_into(target, sources)
        result = self.live[key].tobytes()
        with self.lock:
            if self.cached + total <= self.cache_limit:
                self.free[total].append((key, target))
                self.cached += total
                return result
        self.release(key)
        return result

    def drain(self):
        """Unregister idle receive buffers after the last reader has joined."""
        with self.lock:
            idle = [key for group in self.free.values() for key, _ in group]
            self.free.clear()
            self.cached = 0
        for key in idle:
            self.release(key)


def _send(sock, key, value):
    body = json.dumps(value, separators=(",", ":")).encode()
    sock.sendall(hmac.digest(key, body, hashlib.sha256).hex().encode() + b" " + body + b"\n")


def _recv(sock, key):
    with sock.makefile("rb") as stream:
        line = stream.readline(65536)
    mac, body = line.rstrip(b"\n").split(b" ", 1)
    if not hmac.compare_digest(mac, hmac.digest(key, body, hashlib.sha256).hex().encode()):
        raise ValueError("invalid relay message")
    return json.loads(body)


def relay(address, pool, secret):
    """Optional intermediate hop for trusted peers on an isolated job network."""
    if len(secret) < 32:
        raise ValueError("use a fresh per-run relay secret")

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(120)
            req = _recv(self.request, secret)
            if "release" in req:
                pool.release(req["release"])
                reply = {}
            else:
                sources = [Region(**s) for s in req["pull"]]
                size = sum(s.size for s in sources)
                if not 0 < size <= pool.capacity:
                    raise BufferError("invalid relay request")
                key, dest = pool.keep(np.empty(size, dtype=np.uint8))
                pool.read_into(dest, sources)
                reply = dict(key=key, region=asdict(dest))
            _send(self.request, secret, dict(nonce=req["nonce"], **reply))

    class Server(socketserver.ThreadingTCPServer):
        request_queue_size = 128
        daemon_threads = True

    server = Server(address, Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class Publisher:
    """Store a sample once, then asynchronously pull groups of chunks along common path prefixes."""

    def __init__(self, pool, router, peers, secret, workers=8):
        if peers and len(secret) < 32:
            raise ValueError("use a fresh per-run relay secret")
        self.pool, self.router, self.peers, self.secret = pool, router, peers, secret
        self.workers = ThreadPoolExecutor(workers)

    def _call(self, site, **request):
        nonce = secrets.token_hex(16)
        with socket.create_connection(tuple(self.peers[site]), timeout=120) as sock:
            _send(sock, self.secret, dict(nonce=nonce, **request))
            reply = _recv(sock, self.secret)
        if reply.pop("nonce") != nonce:
            raise ValueError("wrong relay acknowledgement")
        return reply

    def _stage(self, path, parts):
        leases = []
        for site in path[1:-1]:
            reply = self._call(site, pull=[asdict(r) for r in parts])
            dest = Region(**reply["region"])
            if dest.site != site or dest.size != sum(r.size for r in parts):
                raise ValueError("invalid relay descriptor")
            leases.append((site, reply["key"]))
            cursor = 0
            staged = []
            for r in parts:
                staged.append(dest.slice(cursor, r.size))
                cursor += r.size
            parts = staged
        return leases, parts

    def publish(self, data, blocks):
        """Blocks are (offset, byte count, destination site), e.g. R3, support or logits."""
        plan = []
        for offset, count, dst in blocks:
            if offset < 0 or count <= 0 or offset + count > data.nbytes:
                raise ValueError("block outside sample")
            path, _ = self.router.plan(self.pool.site, dst, count)
            if any(hop not in self.peers for hop in path[1:-1]):
                raise ValueError("unconfigured relay")
            plan.append((offset, count, path))
        key, source = self.pool.keep(data)
        original, placed, groups = [], [], defaultdict(list)
        for offset, count, path in plan:
            part = source.slice(offset, count)
            original.append(part)
            placed.append(part)
            if len(path) > 2:
                groups[path].append(len(original) - 1)
        jobs = [
            (indices, self.workers.submit(self._stage, path, [original[i] for i in indices]))
            for path, indices in groups.items()
        ]
        leases = []
        for indices, job in jobs:
            pins, parts = job.result()
            leases.extend(pins)
            for index, part in zip(indices, parts):
                placed[index] = part
        return key, leases, original, placed

    def release(self, key, leases):
        for site, pin in reversed(leases):
            self._call(site, release=pin)
        self.pool.release(key)


def blocks(layout, destinations):
    if len(destinations) != len(layout.stages):
        raise ValueError("missing PP destination")
    for stage, dst in enumerate(destinations):
        for _, _, _, offset, size in layout.chunks(stage):
            yield offset, size, dst


def select(layout, regions, stage, intervals):
    chunks = [(p, i) for p in range(len(layout.stages)) for i, *_ in layout.chunks(p)]
    if len(chunks) != len(regions):
        raise ValueError("incomplete manifest")
    index = dict(zip(chunks, regions))
    return [index[p, i].slice(off, n) for p, i, off, n in layout.spans(stage, intervals)]
