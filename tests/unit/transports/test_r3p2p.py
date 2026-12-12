"""CPU-only routing and layout checks independent of a running fabric."""

from concurrent.futures import ThreadPoolExecutor
from itertools import permutations

import numpy as np
import pytest

from prime_rl.transports.r3p2p.layout import Layout, packed_ranges, zigzag
from prime_rl.transports.r3p2p.routing import Link, Router
from prime_rl.transports.r3p2p.transport import Region, blocks, select


def test_shortest_path_matches_exhaustive_simple_paths():
    rng = np.random.default_rng(123)
    sites = "abcd"
    links = [
        Link(a, b, int(rng.integers(1, 12)), int(rng.integers(1, 5000)), i % 3)
        for i, (a, b) in enumerate(permutations(sites, 2))
    ]
    router = Router(links)
    for a, b in permutations(sites, 2):
        via = set(sites) - {a, b}
        for size in [1, 1 << 20, 20 << 20, 160 << 20]:

            def cost(path):
                return sum(router.edges[i][j].finish(0, 0, size)[1] for i, j in zip(path, path[1:]))

            routes = [(a, *p, b) for n in range(3) for p in permutations(via, n)]
            path, eta = router.plan(a, b, size, reserve=False, now=0)
            assert eta == pytest.approx(min(map(cost, routes)))
            assert cost(path) == pytest.approx(eta)


def test_link_reservations_do_not_race():
    router = Router([Link("s", "t", 0, 1), Link("s", "r", 0, 2), Link("r", "t", 0, 2)])
    with ThreadPoolExecutor(8) as workers:
        plans = list(workers.map(lambda _: router.plan("s", "t", 1 << 20, now=0), range(60)))
    assert len({p for p, _ in plans}) == 2
    assert max(eta for _, eta in plans) <= 21
    assert router.plan("t", "t", 4, now=0) == (("t",), 0)
    with pytest.raises(ValueError, match="no route"):
        router.plan("t", "s", 1)
    with pytest.raises(ValueError):
        Link("a", "b", float("nan"), 1)


@pytest.mark.parametrize("n,cp", [(3, 4), (17, 4), (48, 8), (128, 4)])
def test_zigzag_pp_exact_cover(n, cp):
    layout = Layout(n, 5, 2, "int16", cp, ((0, 3), (2, 1, 4)))
    raw = np.arange(n * 5 * 2, dtype=np.int16).reshape(n, 5, 2)
    packed = layout.pack(raw)
    source = Region("producer", "host", 0, packed.nbytes)
    chunks = [source.slice(offset, size) for offset, size, _ in blocks(layout, ["x", "y"])]
    reads = np.zeros(source.size, dtype=np.uint8)
    for pp, ids in enumerate(layout.stages):
        for r in range(cp):
            spans = zigzag(n, cp, r)
            regions = select(layout, chunks, pp, spans)
            pieces = []
            for part in regions:
                idx = slice(part.address, part.address + part.size)
                reads[idx] += 1
                pieces.append(packed[idx].tobytes())
            assert b"".join(pieces) == b"".join(raw[lo:hi, ids, :].tobytes() for lo, hi in spans)
    assert np.all(reads == 1)


@pytest.mark.parametrize("lengths,pad,cp", [([17, 13, 9], 1, 4), ([2, 1], 13, 8), ([5, 1, 10], 0, 2)])
def test_real_packing_layout_with_truncation_and_tiled_padding(lengths, pad, cp):
    docs = [np.arange(n + 3) + i * 100 for i, n in enumerate(lengths)]
    flat = np.concatenate([a[:n] for a, n in zip(docs, lengths)])
    for r, expected in enumerate(np.split(np.resize(flat, len(flat) + pad), cp)):
        parts = [docs[i][lo:hi] for i, lo, hi in packed_ranges(lengths, pad, cp, r)]
        np.testing.assert_array_equal(np.concatenate(parts), expected)


def test_invalid_span_or_layer_mapping():
    with pytest.raises(ValueError):
        Layout(5, 3, 2, "uint8", 4, ((0, 1), (1,)))
    with pytest.raises(ValueError):
        Region("producer", "host", 7, 32).slice(16, 17)
