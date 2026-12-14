import argparse
import json
import os
import re
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

parser = argparse.ArgumentParser()
parser.add_argument("host")
parser.add_argument("base_port", type=int)
parser.add_argument("replicas", type=int)
parser.add_argument("state", type=Path)
parser.add_argument("record", type=Path)
args = parser.parse_args()
target = int(os.environ.get("PRL_TARGET_STEPS", "20"))
http = build_opener(ProxyHandler({}))
urls = [f"http://{args.host}:{port}/weight_version" for port in range(args.base_port, args.base_port + args.replicas)]
deadline = time.monotonic() + 900
versions = {}
while time.monotonic() < deadline:
    for url in urls:
        if versions.get(url) == target:
            continue
        try:
            with http.open(url, timeout=5) as response:
                versions[url] = json.load(response)["version"]
        except (URLError, TimeoutError):
            continue
    if all(versions.get(url) == target for url in urls):
        break
    time.sleep(2)
else:
    raise TimeoutError(f"Final engine policy versions: {versions}")

expected = {f"step_{i}" for i in range(target + 1)}
weights = [json.loads((args.state / f"{name}.json").read_text()) for name in sorted(expected)]
if {event["version"] for event in weights} != expected or any(
    event["event"] != "weight_version_mooncake" for event in weights
):
    raise RuntimeError("Missing Mooncake weight version acknowledgments")
deltas = [event for event in weights if event["version"] != "step_0"]
if any(not re.fullmatch("[0-9a-f]{64}", e.get("expert_sha256", "")) for e in deltas):
    raise RuntimeError("Missing eight-rank expert checksum")
samples = []
directory = args.state / "r3-receipts"
for step in range(1, target + 1):
    for rank in range(8):
        record = json.loads((directory / f"step-{step}-rank-{rank}.json").read_text())
        if (record["step"], record["rank"], record["cp"], record["cp_rank"]) != (step, rank, 4, rank % 4):
            raise RuntimeError("Incorrect Mooncake rank receipt")
        if not record["rows"]:
            raise RuntimeError("Missing Mooncake rank READs")
        samples.extend(record["rows"])
if not samples or any(
    e["shape"] != [e["r3_bytes"] // 320, 40, 8] or e["dtype"] != "uint8" or e["r3_bytes"] <= 0 or e["r3_bytes"] % 320
    for e in samples
):
    raise RuntimeError("Incomplete route information in the training samples")
unique_samples = {e["sha256"]: e for e in samples}
result = dict(
    complete=True,
    transport="mooncake",
    target_steps=target,
    versions=versions,
    weight_versions=len(weights),
    verified_expert_versions=len(deltas),
    delta_bytes=sum(e["bytes"] for e in deltas),
    rank_reads=len(samples),
    unique_rank_slices=len(unique_samples),
    route_bytes=sum(e["r3_bytes"] for e in samples),
    unique_route_bytes=sum(e["r3_bytes"] for e in unique_samples.values()),
)
if os.environ.get("PRL_POLICY_ORIGIN") == "original" and os.environ.get("PRL_EXPECTED_CONTEXT") == "83968":
    run_dir = args.record.parents[2]
    resolved = run_dir / "configs/latest/resolved"
    trainer = json.loads((resolved / "trainer.json").read_text())
    orch = json.loads((resolved / "orchestrator.json").read_text())
    cap = orch["train"]["sampling"]["max_completion_tokens"]
    context = trainer["model"]["seq_len"]
    if (target, cap, context) != (20, 81920, 83968) or trainer["resume"] is not None:
        raise ValueError("The live run did not resolve to the requested fresh 20-step configuration")
    trainer_text = re.sub(r"\x1b\[[0-9;]*m", "", (args.record.parent / "trainer.log").read_text())
    steps = sorted({int(i) for i in re.findall(r"\bStep (\d+) \|[^\n]*?\| Loss ", trainer_text)})
    if steps != list(range(1, target + 1)) or f"RL trainer finished at step {target}" not in trainer_text:
        raise ValueError(f"Incomplete trainer optimizer history: {steps}")
    baseline = json.loads((args.state / "baseline_mooncake.json").read_text())
    probe = json.loads((args.state / "engine_r3_probe_mooncake.json").read_text())
    source = json.loads((args.state / "engine_r3_probe_source.json").read_text())
    if (probe["shape"], probe["r3_bytes"]) != ([cap, 40, 8], cap * 320) or source["route_sha256"] != probe[
        "route_sha256"
    ]:
        raise ValueError("The native 80K R3 probe did not match between the two nodes")
    result.update(
        origin="original",
        origin_step=0,
        optimizer_steps=steps,
        completion_cap=cap,
        context_tokens=context,
        baseline_shards=baseline["shards"],
        baseline_mooncake_bytes=baseline["bytes"],
        engine_r3_probe_bytes=probe["r3_bytes"],
        engine_r3_route_sha256=probe["route_sha256"],
        longest_training_sequence=max(e.get("longest", e["shape"][0]) for e in samples),
    )
sync_rows = [json.loads(line) for line in (args.record.parent / "sync-batches.jsonl").read_text().splitlines()]
if [row["step"] for row in sync_rows] != list(range(1, target + 1)):
    raise ValueError("Missing a synchronous batch receipt")
for row in sync_rows:
    step = row["step"]
    if (
        row["engines"] != [step - 1] * 8
        or row["token_version"] != step - 1
        or row["samples"] != 32
        or row["inflight"] != 0
        or row["labeled_tokens"] <= 0
    ):
        raise ValueError(f"Invalid synchronous batch receipt for step {step}")
result.update(
    strict_on_policy=True,
    synchronous_steps=len(sync_rows),
    max_staleness=0,
    labeled_generation_tokens=sum(row["labeled_tokens"] for row in sync_rows),
)
tmp = args.record.with_suffix(".tmp")
tmp.write_text(json.dumps(result, indent=2) + "\n")
tmp.replace(args.record)
unit = "Mooncake rank reads"
print(f"Verified final policy on {len(urls)} engines and {len(samples)} {unit}", flush=True)
