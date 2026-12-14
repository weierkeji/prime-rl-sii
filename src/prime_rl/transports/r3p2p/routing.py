"""Earliest-arrival routes for directed, store-and-forward links."""

from __future__ import annotations

import heapq
import math
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Link:
    src: str
    dst: str
    latency_ms: float
    mib_s: float
    queue_ms: float = 0

    def __post_init__(self):
        if (
            not all(map(math.isfinite, (self.latency_ms, self.mib_s, self.queue_ms)))
            or self.mib_s <= 0
            or min(self.latency_ms, self.queue_ms) < 0
        ):
            raise ValueError("links require finite positive throughput and nonnegative delay")

    def finish(self, arrival, available, size):
        free = max(arrival, available) + self.queue_ms / 1000 + size / (self.mib_s * 2**20)
        return free, free + self.latency_ms / 1000


class Router:
    """FIFO time-dependent Dijkstra. Concurrent writers on the same router share reservations."""

    def __init__(self, links):
        self.edges = {}
        self.available = {}
        self.lock = threading.Lock()
        for edge in links:
            dest = self.edges.setdefault(edge.src, {})
            if edge.dst in dest:
                raise ValueError("duplicate edge")
            dest[edge.dst] = edge

    def _tree(self, src, targets, size, start, allowed):
        # With independent FIFO links, any broadcast must reach each terminal no
        # earlier than its fastest path. The Dijkstra predecessor tree achieves
        # all these lower bounds simultaneously. Only keep ancestors of terminals.
        remaining = set(targets)
        queue = [(start, (src,))]
        settled = {}
        while queue and remaining:
            arrival, path = heapq.heappop(queue)
            node = path[-1]
            if node in settled:
                continue
            settled[node] = (arrival, path)
            remaining.discard(node)
            if not remaining:
                break
            for peer, edge in self.edges.get(node, {}).items():
                if peer in settled or (allowed is not None and peer not in allowed):
                    continue
                _, eta = edge.finish(arrival, self.available.get((node, peer), start), size)
                heapq.heappush(queue, (eta, (*path, peer)))
        if remaining:
            raise ValueError(f"no route from {src} to {sorted(remaining)}")
        paths = {t: settled[t][1] for t in sorted(targets)}
        used = {v for path in paths.values() for v in path}
        edges = tuple((path[-2], v) for v, (_, path) in settled.items() if v in used and v != src)
        return BroadcastPlan(src, size, paths, {t: settled[t][0] - start for t in paths}, edges)

    def _reserve(self, tree, start):
        arrival = {tree.src: start}
        for a, b in tree.edges:
            self.available[a, b], arrival[b] = self.edges[a][b].finish(
                arrival[a], self.available.get((a, b), start), tree.size
            )

    def broadcast(self, src, targets, size, *, free_bytes=None, reserve=True, now=None):
        """Plan a single immutable buffer. Eligible forwarders and receivers need one copy each."""
        if isinstance(targets, str):
            raise ValueError("broadcast needs a collection of rank IDs")
        targets = set(targets)
        if size <= 0 or not targets:
            raise ValueError("empty broadcast")
        allowed = None
        if free_bytes is not None:
            allowed = {s for s, space in free_bytes.items() if space >= size}
            missing = targets - {src} - allowed
            if missing:
                raise BufferError(f"insufficient destination space on {sorted(missing)}")
        with self.lock:
            start = time.monotonic() if now is None else now
            tree = self._tree(src, targets, size, start, allowed)
            if reserve:
                self._reserve(tree, start)
            return tree

    def plan(self, src, dst, size, *, reserve=True, now=None):
        tree = self.broadcast(src, [dst], size, reserve=reserve, now=now)
        return tree.paths[dst], tree.completion_s


@dataclass(frozen=True)
class BroadcastPlan:
    src: str
    size: int
    paths: dict[str, tuple[str, ...]]
    arrivals_s: dict[str, float]
    edges: tuple[tuple[str, str], ...]

    @property
    def completion_s(self):
        return max(self.arrivals_s.values())

    @property
    def required_bytes(self):
        return {rank: self.size for _, rank in self.edges}
