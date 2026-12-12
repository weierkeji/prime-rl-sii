"""Mooncake control loop for model bootstrap and strict, multi-rollout policy updates."""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

import msgspec
import numpy as np

from prime_rl.transports.r3p2p.artifacts import ArtifactPeer, wait, write
from prime_rl.transports.r3p2p.transport import Region

PROBE_TOKENS = int(os.environ.get("PRL_R3_PROBE_TOKENS", "81920"))
LOCAL = Path(os.environ["PRL_LOCAL_DIR"])
MODEL = LOCAL / "model/Qwen/Qwen3.6-35B-A3B"
BROADCAST = LOCAL / "broadcasts"
HTTP = build_opener(ProxyHandler({}))


def report(event, **values):
    record = {"time": time.time(), "event": event, **values}
    if event in ("baseline_mooncake", "engine_r3_probe_mooncake", "engine_r3_probe_source", "weight_version_mooncake"):
        name = values.get("version", event)
        write(Path(os.environ["PRL_TRANSFER_STATE"]) / f"{name}.json", record)
    print(json.dumps(record), flush=True)


def verify_decoder(stage):
    # Compare the live engines on both sides of the initial checkpoint index build.
    prompt, expected = {
        "boot": ("What is 1+1? Reply with only the digit.", "2"),
        "policy0": ("What is 7 minus 3? Reply with only the digit.", "4"),
    }[stage]

    def check(port):
        base = f"http://127.0.0.1:{port}"
        http = build_opener(ProxyHandler({}))
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            try:
                with http.open(base + "/v1/models", timeout=5) as response:
                    model = json.load(response)["data"][0]["id"]
                if stage == "boot":
                    break
                with http.open(base + "/weight_version", timeout=5) as response:
                    if json.load(response)["version"] == 0:
                        break
            except (URLError, TimeoutError):
                pass
            time.sleep(1)
        else:
            raise TimeoutError(f"Engine {port} did not reach {stage}")
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = Request(
            base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with http.open(request, timeout=120) as response:
            reply = json.load(response)
        answer = (reply["choices"][0]["message"].get("content") or "").strip()
        numbers = re.findall(r"[0-9]+", answer)
        correct = numbers == [expected] and len(answer) < 60
        report(
            "decoder_sanity",
            phase=stage,
            port=port,
            correct=correct,
            completion_tokens=reply["usage"]["completion_tokens"],
            answer_length=len(answer),
        )
        return correct

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(check, range(8100, 8108)))
    if not all(outcomes):
        raise ValueError(f"Incorrect greedy arithmetic at {stage} on {outcomes.count(False)} of 8 replicas")


def live_routing_probe():
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    text = "Find the sum of the following integers.\n" + ", ".join(str(i) for i in range(PROBE_TOKENS))
    ids = tokenizer.encode(text, add_special_tokens=False).ids[:PROBE_TOKENS]
    if len(ids) != PROBE_TOKENS:
        raise ValueError(f"Incomplete {PROBE_TOKENS}-token routing probe prompt")
    request = Request(
        "http://127.0.0.1:8100/inference/v1/generate",
        data=json.dumps(
            {
                "model": str(MODEL),
                "token_ids": ids,
                "sampling_params": {"max_tokens": 1, "temperature": 0, "routed_experts_prompt_start": 0},
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with HTTP.open(request, timeout=180) as response:
        choice = json.load(response)["choices"][0]
    routing = choice["routed_experts"]
    rows = base64.b64decode(routing["data"], validate=True)
    if (
        len(choice["token_ids"]) != 1
        or routing["start"] != 0
        or routing["shape"] != [len(ids), 40, 8]
        or routing["dtype"] != "uint8"
        or len(rows) != len(ids) * 40 * 8
    ):
        raise ValueError("Engine returned incomplete forwarding decisions")
    routes = np.frombuffer(rows, dtype=np.uint8).reshape(len(ids), 40, 8)
    if not (np.diff(np.sort(routes[:64], axis=-1), axis=-1) != 0).all(axis=-1).any():
        raise ValueError("Engine did not return any distinct top-8 decisions in the probe prefix")
    report("engine_r3_probe_source", tokens=len(ids), r3_bytes=len(rows), route_sha256=hashlib.sha256(rows).hexdigest())
    return routes


def combine_expert_checks(parts):
    names = {
        f"model.language_model.layers.{i}.mlp.experts.{key}" for i in range(40) for key in ("gate_up_proj", "down_proj")
    }
    if len(parts) != 8 or any(set(rank) != names for rank in parts):
        raise ValueError("Expected all 80 expert tensors on each of the eight inference ranks")
    verified = {}
    for name in sorted(names):
        rows = [rank[name] for rank in parts]
        full, expected = rows[0][2:]
        if (
            any(row[2:] != [full, expected] for row in rows)
            or sum(row[0] for row in rows) != full
            or (sum(row[1] for row in rows) - expected) % (1 << 64)
        ):
            raise ValueError(f"Expert shards diverged from trainer for {name}")
        verified[name] = expected
    return hashlib.sha256(msgspec.json.encode(verified)).hexdigest()


def verify_expert_version(version):
    directory = LOCAL / "expert-checks" / version
    paths = [directory / f"rank_{rank}.json" for rank in range(8)]
    deadline = time.monotonic() + 900
    while not all(path.is_file() for path in paths):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Incomplete expert checksum reports for {version}")
        time.sleep(0.2)
    parts = [msgspec.json.decode(path.read_bytes(), type=dict[str, list[int]]) for path in paths]
    digest = combine_expert_checks(parts)
    report("ep_weight_verification", version=version, ranks=8, tensors=80, sha256=digest)
    return digest


def configuration():
    if path := os.getenv("PRL_WEIGHT_CONFIG"):
        return json.loads(Path(path).read_text())
    fabric = os.getenv("PRL_MOONCAKE_PROTOCOL", "tcp")
    return dict(
        source="train",
        targets=["local"],
        ranks={r: dict(capacity=256 << 20, protocol=fabric) for r in ("train", "local")},
        links=[dict(src="train", dst="local", latency_ms=0.15, mib_s=3900)],
    )


def baseline(peer):
    if peer.source:
        source = Path(os.environ["PRL_MODEL_SOURCE"])
        index = json.loads((source / "model.safetensors.index.json").read_text())
        shards = set(index["weight_map"].values())
        files = [x for x in sorted(source.iterdir()) if x.is_file() and not x.name.startswith(".")]
        if {x.name for x in files if x.suffix == ".safetensors"} != shards:
            raise ValueError("Model shards do not match index")
        MODEL.mkdir(parents=True)
        for path in files:
            shutil.copyfile(path, MODEL / path.name)
    size = peer.transfer("model", MODEL)
    if peer.source:
        report("baseline_mooncake", files=len(files), shards=len(shards), bytes=size)
        write(peer.control / "model-ready", True)


def probe(peer):
    primary = peer.targets[0]
    if not peer.source and peer.rank != primary:
        return
    source = peer.config["source"]
    specs = peer.config["ranks"]
    block = min(specs[r]["capacity"] - specs[r].get("occupied", 0) for r in (source, primary))
    size = PROBE_TOKENS * 320
    if not peer.source:
        verify_decoder("boot")
        rows = live_routing_probe().reshape(-1)
        for offset in range(0, size, block):
            key, region = peer.pool.keep(rows[offset : offset + block])
            peer.channels.send(source, f"probe-{offset}", asdict(region))
            peer.channels.receive(source, f"probe-ack-{offset}")
            peer.pool.release(key)
        peer.channels.send(source, "probe-digest", hashlib.sha256(rows).hexdigest())
        return
    digest = hashlib.sha256()
    for offset in range(0, size, block):
        region = Region(**peer.channels.receive(primary, f"probe-{offset}"))
        if region.site != primary or region.size != min(block, size - offset):
            raise ValueError("invalid R3 probe")
        digest.update(peer.pool.read([region]))
        peer.channels.send(primary, f"probe-ack-{offset}", True)
    if digest.hexdigest() != peer.channels.receive(primary, "probe-digest"):
        raise ValueError("native routing probe digest mismatch")
    report("engine_r3_probe_mooncake", shape=[PROBE_TOKENS, 40, 8], route_sha256=digest.hexdigest(), r3_bytes=size)


def serve_version(name):
    version = int(name.removeprefix("step_"))
    digest = ""
    if version == 0:
        verify_decoder("policy0")
        (LOCAL / "decoder-ready").write_text("ok\n")
    else:
        digest = verify_expert_version(name)
    deadline = time.monotonic() + 900
    for port in range(8100, 8108):
        while time.monotonic() < deadline:
            try:
                with HTTP.open(f"http://127.0.0.1:{port}/weight_version", timeout=5) as response:
                    if json.load(response)["version"] == version:
                        break
            except (URLError, TimeoutError):
                pass
            time.sleep(0.2)
        else:
            raise TimeoutError(f"Engine {port} did not serve v{version}")
    return digest


def layouts():
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        files = {f.name: json.loads(f.read_text()) for f in (BROADCAST / "engine_layout").glob("rank_*.json")}
        if files and len(files) == max(v["world_size"] for v in files.values()):
            return files
        time.sleep(0.2)
    raise TimeoutError("incomplete engine layout")


def publish_version(peer, step):
    name = f"step_{step}"
    source = BROADCAST / name
    stage = LOCAL / "incoming" / name
    if peer.source:
        deadline = time.monotonic() + 86400
        while not (source / ".finished").is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"missing completed version {name}")
            time.sleep(0.1)
    if step == 0:
        if peer.source:
            write(peer.control / "start-probe", True)
        else:
            wait(peer.control / "start-probe", timeout=86400)
        probe(peer)
    size = peer.transfer(name, source if peer.source else stage)
    folder = peer.control / name
    if not peer.source:
        if not (stage / ".finished").is_file():
            raise ValueError("Missing version completion marker")
        stage.rename(source)
        digest = serve_version(name)
        write(folder / f"applied-{peer.rank}", [digest, layouts() if step == 0 else None])
        return
    receipts = [wait(folder / f"applied-{rank}", timeout=2400) for rank in peer.targets]
    digest, layout = receipts[0]
    if any(receipt != receipts[0] for receipt in receipts):
        raise ValueError("Rollout checksums or layouts disagree")
    if step:
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Missing expert verification")
    else:
        directory = BROADCAST / "engine_layout"
        directory.mkdir(exist_ok=True)
        for filename, data in layout.items():
            if not re.fullmatch(r"rank_[0-9]+\.json", filename) or not isinstance(data.get("fp8"), dict):
                raise ValueError("Invalid engine layout")
            write(directory / filename, data)
    applied = Path(os.environ["PRL_SYNC_RECEIPTS"])
    applied.mkdir(exist_ok=True)
    report("weight_version_mooncake", version=name, bytes=size, targets=peer.targets, expert_sha256=digest)
    (applied / name).touch()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["trainer", "rollout"])
    parser.add_argument("--site")
    args = parser.parse_args()
    cfg = configuration()
    if not any({e["src"], e["dst"]} == {cfg["source"], cfg["targets"][0]} for e in cfg["links"]):
        raise ValueError("primary rollout and trainer need a probe connection")
    rank = cfg["source"] if args.role == "trainer" else args.site or cfg["targets"][0]
    if args.role == "rollout" and rank not in cfg["targets"]:
        raise ValueError("unknown rollout rank")
    peer = ArtifactPeer(cfg, rank, os.environ["PRL_NODE_IP"], Path(os.environ["PRL_TRANSFER_STATE"]))
    BROADCAST.mkdir(parents=True, exist_ok=True)
    baseline(peer)
    for step in range(int(os.environ["PRL_TARGET_STEPS"]) + 1):
        publish_version(peer, step)
    peer.channels.close()
    report("sync_complete", site=rank, peak_bytes=peer.peak, read_bytes=dict(peer.pool.protocol_bytes))
    write(peer.control / f"sync-complete-{rank}", True)


if __name__ == "__main__":
    main()
