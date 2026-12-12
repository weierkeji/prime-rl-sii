# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["ortools==9.14.6206"]
# ///
"""CPU simulation of versioned sparse weight broadcasts. No tensors or network traffic."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from ortools.sat.python import cp_model

from prime_rl.transports.r3p2p.routing import Link, Router


@dataclass(frozen=True)
class Transfer:
    part: int
    src: str
    dst: str
    start: int
    end: int


def duration(edge, size):
    return math.ceil(edge.finish(0, 0, size)[1] * 1e6)


def verify(source, targets, limits, links, sizes, transfers):
    """Replay the schedule independently of CP-SAT. All intervals are half open."""
    arrivals = {}
    tx, rx, memory = defaultdict(list), defaultdict(list), defaultdict(list)
    edge_map = {(e.src, e.dst): e for e in links}
    holds = {}
    for op in sorted(transfers, key=lambda x: x.start):
        i, a, b = op.part, op.src, op.dst
        assert 0 <= i < len(sizes) and b != source and a != b
        assert op.start >= 0 and op.end - op.start == duration(edge_map[a, b], sizes[i])
        assert (b, i) not in arrivals
        if a != source:
            assert arrivals[a, i] <= op.start
        arrivals[b, i] = op.end
        holds[b, i] = (op.start, op.end)
        holds[a, i] = (holds.get((a, i), (op.start,))[0], op.end)
        tx[a].append((op.start, op.end))
        rx[b].append((op.start, op.end))
    for spans in (*tx.values(), *rx.values()):
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    for (rank, i), (start, end) in holds.items():
        memory[rank].extend([(start, sizes[i]), (end, -sizes[i])])
    peaks = {}
    for rank, limit in limits.items():
        peak = used = 0
        for _, delta in sorted(memory[rank]):
            used += delta
            peak = max(peak, used)
            assert 0 <= used <= limit
        assert used == 0
        peaks[rank] = peak
    complete = {rank: max(arrivals[rank, i] for i in range(len(sizes))) for rank in targets}
    return dict(
        peak_bytes=peaks,
        received_us=complete,
        makespan_us=max(complete.values()),
        trainer_bytes=sum(sizes[t.part] for t in transfers if t.src == source),
        wire_bytes=sum(sizes[t.part] for t in transfers),
    )


def solve(source, targets, links, limits, sizes, *, timeout=10):
    """Choose a directed broadcast tree per chunk and schedule all chunks together."""
    targets = set(targets) - {source}
    if not targets or not sizes or min(sizes) <= 0 or min(limits.values()) < 0:
        raise ValueError("invalid transfer or capacity")
    if any(limits[v] < max(sizes) for v in targets | {source}):
        return {"status": "INFEASIBLE"}
    router = Router(links)
    model = cp_model.CpModel()
    horizon = sum(max(duration(e, s) for e in links) for s in sizes) * len(limits)
    tx, rx, buffers = defaultdict(list), defaultdict(list), defaultdict(list)
    arcs = []
    resources = defaultdict(list)
    last_start = {}
    done = model.new_int_var(0, horizon, "done")
    for i, size in enumerate(sizes):
        try:
            tree = router.broadcast(source, targets, size, free_bytes=limits, now=0, reserve=False)
        except ValueError:
            return {"status": "INFEASIBLE"}
        model.add(done >= math.floor(tree.completion_s * 1e6))
        eligible = {r for r, free in limits.items() if free >= size}
        active, begin, ready, end = {}, {}, {}, {}
        for r in sorted(eligible):
            active[r] = model.new_bool_var(f"active_{i}_{r}")
            if r in targets or r == source:
                model.add(active[r] == 1)
            begin[r] = model.new_int_var(0, horizon, f"begin_{i}_{r}")
            ready[r] = model.new_int_var(0, horizon, f"ready_{i}_{r}")
            end[r] = model.new_int_var(0, horizon, f"end_{i}_{r}")
            model.add(end[r] >= ready[r])
            model.add(end[r] <= done)
            span = model.new_int_var(0, horizon, "")
            hold = model.new_optional_interval_var(begin[r], span, end[r], active[r], "")
            buffers[r].append((hold, size))
        # The trainer materializes one version slice just before its first send.
        model.add(ready[source] == begin[source])
        if size in last_start:
            model.add(begin[source] >= last_start[size])
        last_start[size] = begin[source]
        incoming, outgoing = defaultdict(list), defaultdict(list)
        last_use = defaultdict(list)
        source_starts = []
        for edge in links:
            a, b = edge.src, edge.dst
            if a not in eligible or b not in eligible or a == b or b == source:
                continue
            use = model.new_bool_var(f"send_{i}_{a}_{b}")
            interval = model.new_optional_interval_var(begin[b], duration(edge, size), ready[b], use, "")
            busy = duration(edge, size) * use
            resources[a, "tx"].append(busy)
            resources[b, "rx"].append(busy)
            if a == source:
                first = model.new_int_var(0, horizon, "")
                model.add(first == begin[b]).only_enforce_if(use)
                model.add(first == horizon).only_enforce_if(~use)
                source_starts.append(first)
            last = model.new_int_var(0, horizon, "")
            model.add(last == ready[b]).only_enforce_if(use)
            model.add(last == 0).only_enforce_if(~use)
            last_use[a].append(last)
            tx[a].append(interval)
            rx[b].append(interval)
            incoming[b].append(use)
            outgoing[a].append(use)
            model.add_implication(use, active[a])
            # Positive durations and receive-before-forward exclude cycles.
            model.add(begin[b] >= ready[a]).only_enforce_if(use)
            model.add(end[a] >= ready[b]).only_enforce_if(use)
            arcs.append((use, i, a, b, begin[b], ready[b]))
        model.add_min_equality(begin[source], source_starts)
        for r in sorted(eligible):
            model.add_max_equality(end[r], [ready[r], *last_use[r]])
        for r in sorted(eligible - {source}):
            model.add(sum(incoming[r]) == active[r])
            if r not in targets:
                model.add(sum(outgoing[r]) >= active[r])
    for load in resources.values():
        model.add(done >= sum(load))
    for rank in sorted(limits):
        if len(sizes) > 1 and sum(sorted(sizes)[:2]) > limits[rank]:
            # A single buffer cannot simultaneously receive a second chunk and forward the first.
            model.add_no_overlap([*tx[rank], *rx[rank]])
            model.add(done >= sum(resources[rank, "tx"]) + sum(resources[rank, "rx"]))
    for jobs in (*tx.values(), *rx.values()):
        model.add_no_overlap(jobs)
    for rank, holds in buffers.items():
        intervals, sizes_at_rank = zip(*holds)
        model.add_cumulative(intervals, sizes_at_rank, limits[rank])
    model.minimize(done)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 4
    solver.parameters.random_seed = 42
    solver.parameters.max_time_in_seconds = timeout
    status = solver.solve(model)
    result = dict(status=solver.status_name(status), lower_bound_us=round(solver.best_objective_bound))
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return result
    transfers = sorted(
        (
            Transfer(i, a, b, solver.value(start), solver.value(end))
            for use, i, a, b, start, end in arcs
            if solver.value(use)
        ),
        key=lambda x: x.start,
    )
    result.update(verify(source, targets, limits, links, sizes, transfers))
    assert result["lower_bound_us"] <= result["makespan_us"] <= solver.value(done)
    result["gap"] = 1 - result["lower_bound_us"] / result["makespan_us"]
    result["transfers"] = [asdict(t) for t in transfers]
    return result


def binomial_edges(source, targets, links):
    """Naive rank-order doubling. Parent of rank i clears the most significant bit."""
    ranks = [source, *targets]
    tree = {(ranks[i - (1 << (i.bit_length() - 1))], ranks[i]) for i in range(1, len(ranks))}
    return [e for e in links if (e.src, e.dst) in tree]


def compare(config, timeout):
    source, targets = config["source"], config["targets"]
    limits = {r: spec["capacity"] - spec.get("occupied", 0) for r, spec in config["ranks"].items()}
    links = [Link(**edge) for edge in config["links"]]
    total = config["payload_bytes"]
    output = {}
    if not targets or len(set([source, *targets])) != len(targets) + 1:
        raise ValueError("expected distinct source and receivers")
    if total <= 0 or not config["chunk_bytes"] or min(config["chunk_bytes"]) <= 0 or timeout <= 0:
        raise ValueError("positive payload, chunk sizes and time limit required")
    if any(not 0 <= spec.get("occupied", 0) <= spec["capacity"] for spec in config["ranks"].values()):
        raise ValueError("invalid occupied bytes")
    for name, edges in [
        ("direct", [e for e in links if e.src == source and e.dst in targets]),
        ("binomial", binomial_edges(source, targets, links)),
        ("broadcast", links),
    ]:
        trials, best = [], None
        for block in config["chunk_bytes"]:
            sizes = [min(block, total - offset) for offset in range(0, total, block)]
            attempt = solve(source, targets, edges, limits, sizes, timeout=timeout)
            attempt.update(chunk_bytes=block)
            if "makespan_us" in attempt and (best is None or attempt["makespan_us"] < best["makespan_us"]):
                best = attempt
            trials.append({k: v for k, v in attempt.items() if k != "transfers"})
        if best is None:
            raise ValueError(f"no feasible schedule found for {name}: {trials}")
        lower = min(t.get("lower_bound_us", 0) for t in trials if t["status"] != "INFEASIBLE")
        output[name] = dict(best=best, candidates=trials, lower_bound_us=lower, gap=1 - lower / best["makespan_us"])
    for name in ("direct", "binomial"):
        output[f"speedup_vs_{name}"] = output[name]["best"]["makespan_us"] / output["broadcast"]["best"]["makespan_us"]
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--timeout", type=float, default=10, help="seconds per candidate and algorithm")
    parser.add_argument(
        "--export-case", help="emit a training config with this case’s best feasible broadcast schedule"
    )
    args = parser.parse_args()
    configs = json.loads(args.config.read_text())
    if args.export_case:
        cfg = configs[args.export_case]
        best = compare(cfg, args.timeout)["broadcast"]["best"]
        print(json.dumps(dict(cfg, plan=best), indent=2))
    else:
        print(json.dumps({name: compare(cfg, args.timeout) for name, cfg in configs.items()}, indent=2))
