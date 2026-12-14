"""Physical stage-major R3 layout and exact rank-local read plans. All intervals are half-open."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sort_experts(rows, destination):
    """Write [layer, token, expert] without changing the rollout tensor."""
    if rows.shape[-1] != 8:
        destination[:] = rows.swapaxes(0, 1)
        destination.sort(axis=-1)
        return
    # A fixed sorting network compares the same two slots across all token/layer pairs.
    slots = rows.transpose(2, 0, 1).copy()
    low = np.empty_like(slots[0])
    for i, j in (
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (2, 4),
        (3, 5),
        (1, 4),
        (3, 6),
        (1, 2),
        (3, 4),
        (5, 6),
    ):
        np.minimum(slots[i], slots[j], out=low)
        np.maximum(slots[i], slots[j], out=slots[j])
        slots[i] = low
    destination[:] = slots.transpose(2, 1, 0)


def cuts(length: int, cp: int, multiplier: int = 2) -> list[int]:
    if length < 0 or cp < 1 or not isinstance(multiplier, int) or multiplier < 1:
        raise ValueError("invalid length, CP degree or chunk multiplier")
    count = multiplier * cp
    return [length * i // count for i in range(count + 1)]


def zigzag(length: int, cp: int, rank: int):
    if not 0 <= rank < cp:
        raise ValueError("invalid CP rank")
    bounds = cuts(length, cp)
    return [(bounds[i], bounds[i + 1]) for i in (rank, 2 * cp - rank - 1)]


def packed_ranges(lengths, padding, cp, rank):
    """Map Prime's contiguous packed CP slice back onto individual source documents.

    Prime tiles the beginning of the packed routes to generate padding. Repeat the
    same mapping if padding is longer than the packed sequence.
    """
    size = sum(lengths)
    if not lengths or min(lengths) <= 0 or padding < 0 or not 0 <= rank < cp or (size + padding) % cp:
        raise ValueError("invalid packed CP plan")
    width = (size + padding) // cp
    start, stop = rank * width, (rank + 1) * width
    cursor = start // size * size
    while cursor < stop:
        for doc, length in enumerate(lengths):
            lo, hi = max(0, start - cursor), min(length, stop - cursor)
            if lo < hi:
                yield doc, lo, hi
            cursor += length


@dataclass(frozen=True)
class Layout:
    tokens: int
    layers: int
    topk: int
    dtype: str
    cp: int
    stages: tuple
    chunks_per_cp: int = 2

    def __post_init__(self):
        if min(self.tokens, self.layers, self.topk, self.cp) <= 0 or np.dtype(self.dtype).kind not in "iu":
            raise ValueError("invalid R3 tensor")
        if not all(self.stages) or sorted(i for stage in self.stages for i in stage) != list(range(self.layers)):
            raise ValueError("each routing layer must occur exactly once")

    def row(self, pp):
        return len(self.stages[pp]) * self.topk * np.dtype(self.dtype).itemsize

    def chunks(self, pp):
        bounds = cuts(self.tokens, self.cp, self.chunks_per_cp)
        offset = self.tokens * sum(self.row(i) for i in range(pp))
        for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            if hi > lo:
                yield i, lo, hi, offset + lo * self.row(pp), (hi - lo) * self.row(pp)

    def pack(self, routes):
        """Make exactly one contiguous stage-major copy for arbitrary PP/VPP assignments."""
        if routes.shape != (self.tokens, self.layers, self.topk) or routes.dtype != np.dtype(self.dtype):
            raise ValueError("route shape or dtype mismatch")
        flat = np.empty(routes.size, dtype=routes.dtype)
        pos = 0
        for ids in self.stages:
            count = self.tokens * len(ids) * self.topk
            dest = flat[pos : pos + count].reshape(self.tokens, len(ids), self.topk)
            if list(ids) == list(range(ids[0], ids[0] + len(ids))):
                dest[:] = routes[:, ids[0] : ids[-1] + 1]
            else:
                np.take(routes, ids, axis=1, out=dest, mode="clip")
            pos += count
        return flat.view(np.uint8)

    def pack_layer_sorted(self, routes, executor=None):
        """Each independently readable CP frame stores its own sorted [L, T, K] array."""
        if routes.shape != (self.tokens, self.layers, self.topk) or routes.dtype != np.dtype(self.dtype):
            raise ValueError("route shape or dtype mismatch")
        packed = np.empty(routes.nbytes, dtype=np.uint8)

        def pack_frame(job):
            pp, (_, lo, hi, offset, size) = job
            ids = self.stages[pp]
            rows = routes[lo:hi]
            if list(ids) != list(range(self.layers)):
                rows = np.take(rows, ids, axis=1)
            dest = packed[offset : offset + size].view(self.dtype).reshape(len(ids), hi - lo, self.topk)
            _sort_experts(rows, dest)

        jobs = ((pp, chunk) for pp in range(len(self.stages)) for chunk in self.chunks(pp))
        if executor is None:
            for job in jobs:
                pack_frame(job)
        else:
            list(executor.map(pack_frame, jobs))
        return packed

    def unpack_layer_frame(self, pp, frame):
        """Restore token-major offsets for CP slicing, retaining ascending expert order."""
        row_bytes = np.dtype(self.dtype).itemsize * self.topk
        rows = np.frombuffer(frame, dtype=f"V{row_bytes}").reshape(len(self.stages[pp]), -1)
        return memoryview(rows.T.copy()).cast("B")

    def spans(self, pp, intervals):
        """(stage, chunk, byte offset within chunk, bytes) in consumer order."""
        if not 0 <= pp < len(self.stages):
            raise ValueError("invalid stage")
        row = self.row(pp)
        chunks = list(self.chunks(pp))
        for start, end in intervals:
            if not 0 <= start <= end <= self.tokens:
                raise ValueError("invalid token span")
            for i, lo, hi, _, _ in chunks:
                a, b = max(start, lo), min(end, hi)
                if a < b:
                    yield pp, i, (a - lo) * row, (b - a) * row
