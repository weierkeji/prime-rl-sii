"""Single-port scheduling and independent replay for the optional CPU solver."""

import importlib
from pathlib import Path

import pytest

from prime_rl.transports.r3p2p.routing import Link

pytest.importorskip("ortools.sat.python.cp_model")


@pytest.fixture
def sim(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "dev/setup/qwen36-r3-rdma"))
    return importlib.import_module("weight_broadcast")


def test_forwarding_replica_needs_one_buffer_and_releases_it(sim):
    # Durations are 1, 1 and 8 seconds for 1 MiB.
    size = 1 << 20
    links = [Link("t", "a", 0, 1), Link("a", "b", 0, 1), Link("t", "b", 0, 0.125)]
    budgets = dict(t=size, a=size, b=size)

    def run(edges):
        return sim.solve("t", ["a", "b"], edges, budgets, [size] * 2)

    direct = run([links[0], links[-1]])
    assert direct["makespan_us"] == 18_000_000
    limited = run(links)
    assert limited["status"] == "OPTIMAL"
    assert limited["makespan_us"] == 4_000_000
    assert limited["peak_bytes"] == budgets
    budgets["a"] *= 2
    assert run(links)["makespan_us"] == 3_000_000
    budgets["b"] -= 1
    assert run(links)["status"] == "INFEASIBLE"


def test_relay_budget_and_tail(sim):
    size = 1 << 20
    links = [Link("t", "r", 0, 10), Link("r", "a", 0, 10), Link("t", "a", 0, 1)]
    result = sim.solve("t", ["a"], links, dict(t=size, a=size, r=size // 2), [size, size // 2])
    assert result["status"] == "OPTIMAL"
    assert result["peak_bytes"]["r"] == size // 2
    assert any(t["src"] == "t" and t["dst"] == "a" and t["part"] == 0 for t in result["transfers"])


def test_replay_rejects_reuse_before_forward_completes(sim):
    size = 1 << 20
    transfers = [
        sim.Transfer(0, "t", "a", 0, 1000000),
        sim.Transfer(0, "a", "b", 1000000, 2000000),
        sim.Transfer(1, "t", "a", 1000000, 2000000),
        sim.Transfer(1, "a", "b", 2000000, 3000000),
    ]
    links = [Link("t", "a", 0, 1), Link("a", "b", 0, 1)]
    with pytest.raises(AssertionError):
        sim.verify("t", ["a", "b"], dict(t=size, a=size, b=size), links, [size] * 2, transfers)


def test_rank_order_binomial_is_a_stronger_baseline_than_direct(sim):
    # A -> C has no extra direct trainer load. A slower A -> C edge would be a
    # poor fixed choice when B -> C is also available.
    edges = [
        Link("t", "a", 0, 10),
        Link("t", "b", 0, 10),
        Link("t", "c", 0, 1),
        Link("a", "c", 0, 2),
        Link("b", "c", 0, 10),
    ]
    ranks = ["a", "b", "c"]
    fixed = sim.binomial_edges("t", ranks, edges)
    assert {(e.src, e.dst) for e in fixed} == {("t", "a"), ("t", "b"), ("a", "c")}
    size = 1 << 20
    cfg = dict(
        source="t",
        targets=ranks,
        payload_bytes=size,
        chunk_bytes=[size],
        ranks={s: dict(capacity=size + 100, occupied=100) for s in ["t", *ranks]},
        links=[sim.asdict(e) for e in edges],
    )
    out = sim.compare(cfg, timeout=5)
    assert [out[a]["best"]["makespan_us"] for a in ("direct", "binomial", "broadcast")] == [1200000, 600000, 200000]


def test_latency_alone_can_change_the_best_tree(sim):
    size = 1 << 20
    targets = ["local", "fast", "slow"]
    links = [
        Link(src, dst, 0, 1000)
        for src, dst in [("t", "local"), ("t", "fast"), ("t", "slow"), ("local", "slow"), ("fast", "slow")]
    ]
    cfg = dict(
        source="t",
        targets=targets,
        payload_bytes=size,
        chunk_bytes=[size],
        ranks={s: dict(capacity=size) for s in ["t", *targets]},
        links=[sim.asdict(e) for e in links],
    )
    uniform = sim.compare(cfg, timeout=5)
    assert uniform["speedup_vs_binomial"] == 1
    for edge in cfg["links"]:
        if edge["dst"] == "slow" and edge["src"] != "fast":
            edge["latency_ms"] = 5
    asymmetric = sim.compare(cfg, timeout=5)
    assert asymmetric["binomial"]["best"]["makespan_us"] == 7000
    assert asymmetric["broadcast"]["best"]["makespan_us"] == 2000
    assert any(op["src"] == "fast" and op["dst"] == "slow" for op in asymmetric["broadcast"]["best"]["transfers"])
