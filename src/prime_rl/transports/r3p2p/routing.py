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

    def plan(self, src, dst, size, *, reserve=True, now=None):
        if size <= 0:
            raise ValueError("empty transfer")
        with self.lock:
            start = time.monotonic() if now is None else now
            queue = [(start, (src,))]
            seen = set()
            while queue:
                arrival, path = heapq.heappop(queue)
                node = path[-1]
                if node in seen:
                    continue
                seen.add(node)
                if node == dst:
                    if reserve:
                        t = start
                        for a, b in zip(path, path[1:]):
                            self.available[a, b], t = self.edges[a][b].finish(
                                t, self.available.get((a, b), start), size
                            )
                    return path, arrival - start
                for peer, edge in self.edges.get(node, {}).items():
                    if peer not in seen:
                        _, eta = edge.finish(arrival, self.available.get((node, peer), start), size)
                        heapq.heappush(queue, (eta, (*path, peer)))
        raise ValueError(f"no route from {src} to {dst}")
