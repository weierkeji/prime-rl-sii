"""Point-to-point NCCL/IB transport for PR 4085 weight artifacts and R3 sample bodies."""

import argparse
import base64
import hashlib
import hmac
import io
import json
import os
import re
import shutil
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Literal
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import msgspec
import numpy as np
import torch

from prime_rl.transports.batch.types import RoutedExperts, SampleBody

CHUNK = 16 * 1024**2
MAX_FILE = 8 * 1024**3
MAX_BODY = 256 * 1024**2
PROBE_TOKENS = int(os.environ.get("PRL_R3_PROBE_TOKENS", "16384"))
LOCAL = Path(os.environ["PRL_LOCAL_DIR"])
MODEL = LOCAL / "model/Qwen/Qwen3.6-35B-A3B"
BROADCAST = LOCAL / "broadcasts"
HTTP = build_opener(ProxyHandler({}))
BODY = msgspec.msgpack.Decoder(SampleBody)
SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]+")
STEP = re.compile(r"step_[0-9]+")


class Message(msgspec.Struct, forbid_unknown_fields=True):
    op: Literal["hello", "put", "commit", "layouts", "sample", "probe", "r3_probe", "live_r3", "ok"]
    path: str = ""
    size: int = 0
    digest: str = ""
    routed: int = 0
    layouts: dict[str, str] | None = None


LOG_LOCK = threading.Lock()


def report(event, **values):
    with LOG_LOCK:
        print(json.dumps({"time": time.time(), "event": event, **values}), flush=True)


def send_meta(channel, message):
    data = msgspec.json.encode(message)
    if len(data) > 65535:
        raise ValueError("Control message too large")
    channel.write(data + b"\n")
    channel.flush()


def read_meta(channel):
    data = channel.readline(65537)
    if not data or not data.endswith(b"\n") or len(data) > 65536:
        raise ConnectionError("Truncated or oversized control message")
    return msgspec.json.decode(data, type=Message)


def expect(channel):
    answer = read_meta(channel)
    if answer.op != "ok":
        raise ValueError(f"Unexpected response {answer.op}")
    return answer


def local_target(key):
    parts = PurePosixPath(key).parts
    if not parts or len(parts) > 8 or any(not SAFE_NAME.fullmatch(p) or p in (".", "..") for p in parts):
        raise ValueError(f"Invalid file path {key!r}")
    if parts[0] == "model" and len(parts) == 2:
        return MODEL / parts[1]
    if parts[0] == "weight" and len(parts) >= 3 and STEP.fullmatch(parts[1]):
        return LOCAL / "incoming" / Path(*parts[1:])
    raise ValueError(f"Invalid file namespace {key!r}")


class Wire:
    def __init__(self, communicator, rank, channel):
        self.communicator = communicator
        self.rank = rank
        self.channel = channel
        self.lock = threading.Lock()
        self.gpu = torch.empty(CHUNK, dtype=torch.uint8, device="cuda:0")
        self.host = torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True)
        self.host_view = memoryview(self.host.numpy())

    def transfer(self, src, size, stream):
        if not 0 <= size <= MAX_FILE:
            raise ValueError(f"Invalid length {size}")
        digest = hashlib.sha256()
        for offset in range(0, size, CHUNK):
            count = min(CHUNK, size - offset)
            host = self.host_view[:count]
            gpu = self.gpu[:count]
            if self.rank == src:
                if stream.readinto(host) != count:
                    raise EOFError("Source file shortened during transfer")
                digest.update(host)
                gpu.copy_(self.host[:count])
            self.communicator.broadcast(gpu, src=src)
            if self.rank != src:
                self.host[:count].copy_(gpu)
                digest.update(host)
                stream.write(host)
            torch.cuda.synchronize()
        return digest.hexdigest()

    def put(self, path, key):
        size = path.stat().st_size
        with self.lock, path.open("rb") as stream:
            send_meta(self.channel, Message("put", path=key, size=size))
            expect(self.channel)
            digest = self.transfer(1, size, stream)
            if not hmac.compare_digest(digest, expect(self.channel).digest):
                raise ValueError(f"RDMA hash mismatch for {key}")
        return size

    def receive_sample(self, request, event):
        with self.lock:
            send_meta(self.channel, request)
            info = expect(self.channel)
            if not 0 < info.routed <= info.size <= MAX_BODY:
                raise ValueError("Sample lacks routed experts or exceeds the transfer bound")
            stream = io.BytesIO()
            digest = self.transfer(0, info.size, stream)
            if not hmac.compare_digest(digest, info.digest):
                raise ValueError("R3 sample hash mismatch")
            blob = stream.getvalue()
            sample = BODY.decode(blob)
            if sample.routed_experts is None or len(sample.routed_experts.data) != info.routed:
                raise ValueError("R3 route size changed in transit")
            routes = sample.routed_experts
            tokens = len(sample.token_ids) // 4
            if routes.shape != [tokens, 40, 8] or tokens * 40 * 8 * np.dtype(routes.dtype).itemsize != info.routed:
                raise ValueError(f"Unexpected Qwen3.6 routing shape {routes.shape} or dtype {routes.dtype}")
        report(
            event,
            sample_bytes=len(blob),
            r3_bytes=info.routed,
            shape=routes.shape,
            dtype=routes.dtype,
            sha256=digest,
            route_sha256=hashlib.sha256(routes.data).hexdigest(),
        )
        return blob


def get_sample(url, infer_ip):
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname != infer_ip
        or parsed.port is None
        or not re.fullmatch(r"/[a-zA-Z0-9_-]+", parsed.path)
        or parsed.query
    ):
        raise ValueError(f"Unexpected local sample address {url!r}")
    with HTTP.open(url, timeout=120) as response:
        blob = response.read(MAX_BODY + 1)
    sample = BODY.decode(blob)
    if len(blob) > MAX_BODY or sample.routed_experts is None:
        raise ValueError("Invalid sample or missing R3 data")
    return blob, len(sample.routed_experts.data)


def r3_probe():
    tokens = PROBE_TOKENS
    rows = np.arange(tokens * 40 * 8, dtype=np.uint32).astype(np.uint8).reshape(tokens, 40, 8)
    flags = np.ones(tokens, dtype=np.bool_).tobytes()
    body = SampleBody(
        token_ids=np.arange(tokens, dtype=np.int32).tobytes(),
        mask=flags,
        sampled=flags,
        logprobs=bytes(tokens * 4),
        versions=bytes(tokens * 4),
        routed_experts=RoutedExperts(rows.tobytes(), list(rows.shape), str(rows.dtype)),
    )
    return msgspec.msgpack.encode(body), rows.nbytes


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
    body = SampleBody(
        token_ids=np.asarray(ids, np.int32).tobytes(),
        mask=bytes(len(ids)),
        sampled=bytes(len(ids)),
        logprobs=bytes(4 * len(ids)),
        versions=np.full(len(ids), -2, dtype=np.int32).tobytes(),
        routed_experts=RoutedExperts(rows, routing["shape"], routing["dtype"]),
    )
    report("engine_r3_probe_source", tokens=len(ids), r3_bytes=len(rows), route_sha256=hashlib.sha256(rows).hexdigest())
    return msgspec.msgpack.encode(body), len(rows)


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


def receive_commands(wire, infer_ip):
    channel = wire.channel
    while True:
        request = read_meta(channel)
        if request.op == "put":
            target = local_target(request.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + ".partial")
            with temp.open("xb") as stream:
                send_meta(channel, Message("ok"))
                digest = wire.transfer(1, request.size, stream)
            temp.replace(target)
            send_meta(channel, Message("ok", digest=digest))
        elif request.op == "commit":
            if not STEP.fullmatch(request.path):
                raise ValueError("Invalid policy version")
            temporary = LOCAL / "incoming" / request.path
            if not (temporary / ".finished").is_file():
                raise ValueError("Missing policy completion marker")
            temporary.rename(BROADCAST / request.path)
            digest = ""
            if request.path == "step_0":
                verify_decoder("policy0")
                (LOCAL / "decoder-ready").write_text("ok\n")
            elif os.environ.get("PRL_EP_CHECK_RANKS") == "8":
                digest = verify_expert_version(request.path)
            version = int(request.path.removeprefix("step_"))
            deadline = time.monotonic() + 900
            for port in range(8100, 8108):
                while time.monotonic() < deadline:
                    try:
                        with HTTP.open(f"http://127.0.0.1:{port}/weight_version", timeout=5) as response:
                            served = json.load(response)["version"]
                    except (URLError, TimeoutError):
                        served = None
                    if served == version:
                        break
                    time.sleep(0.2)
                else:
                    raise TimeoutError(f"Engine {port} did not serve v{version}")
            send_meta(channel, Message("ok", digest=digest))
        elif request.op == "layouts":
            layouts = {f.name: f.read_text() for f in (BROADCAST / "engine_layout").glob("rank_*.json")}
            send_meta(channel, Message("ok", layouts=layouts))
        elif request.op in ("sample", "r3_probe", "live_r3"):
            if request.op == "live_r3":
                verify_decoder("boot")
                blob, routed = live_routing_probe()
            elif request.op == "sample":
                blob, routed = get_sample(request.path, infer_ip)
            else:
                blob, routed = r3_probe()
            send_meta(channel, Message("ok", size=len(blob), digest=hashlib.sha256(blob).hexdigest(), routed=routed))
            wire.transfer(0, len(blob), io.BytesIO(blob))
        elif request.op == "probe":
            if request.size != CHUNK:
                raise ValueError("Invalid probe size")
            received = io.BytesIO()
            digest = wire.transfer(1, CHUNK, received)
            send_meta(channel, Message("ok", digest=digest))
            received.seek(0)
            wire.transfer(0, CHUNK, received)
        else:
            raise ValueError(f"Unexpected transfer operation {request.op}")


def serve_local(wire):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/sample":
                self.send_error(404)
                return
            size = int(self.headers.get("Content-Length", 0))
            if not 1 <= size <= 4096:
                self.send_error(400)
                return
            blob = wire.receive_sample(Message("sample", path=self.rfile.read(size).decode()), "sample_rdma")
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    class LocalServer(ThreadingHTTPServer):
        request_queue_size = 256
        daemon_threads = True

        def handle_error(self, request, client_address):
            super().handle_error(request, client_address)
            os._exit(1)

    server = LocalServer(("127.0.0.1", 19487), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()


def engine_layout(wire):
    with wire.lock:
        send_meta(wire.channel, Message("layouts"))
        layouts = expect(wire.channel).layouts or {}
    directory = BROADCAST / "engine_layout"
    directory.mkdir(exist_ok=True)
    for name, data in layouts.items():
        if not re.fullmatch(r"rank_[0-9]+\.json", name):
            raise ValueError("Invalid engine layout file")
        value = json.loads(data)
        if not isinstance(value.get("fp8"), dict) or not isinstance(value.get("world_size"), int):
            raise ValueError("Invalid engine layout")
        if not (directory / name).exists():
            temp = directory / (name + ".tmp")
            temp.write_text(data)
            temp.replace(directory / name)
    return bool(layouts) and len(layouts) >= max(json.loads(x)["world_size"] for x in layouts.values())


def publish(wire, ready, infer_ip):
    probe = os.urandom(CHUNK)
    digest = hashlib.sha256(probe).hexdigest()
    send_meta(wire.channel, Message("probe", size=CHUNK))
    wire.transfer(1, CHUNK, io.BytesIO(probe))
    if expect(wire.channel).digest != digest:
        raise ValueError("Trainer-to-inference RDMA probe mismatch")
    if wire.transfer(0, CHUNK, io.BytesIO()) != digest:
        raise ValueError("Inference-to-trainer RDMA probe mismatch")
    report("bidirectional_probe", bytes_each_way=CHUNK, sha256=digest)
    returned = wire.receive_sample(Message("r3_probe"), "r3_probe_rdma")
    if returned != r3_probe()[0]:
        raise ValueError(f"{PROBE_TOKENS}-token R3 probe differs from the reference body")
    source = Path(os.environ["PRL_MODEL_SOURCE"])
    index = json.loads((source / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    files = [x for x in sorted(source.iterdir()) if x.is_file() and not x.name.startswith(".")]
    if {x.name for x in files if x.suffix == ".safetensors"} != shards:
        raise ValueError("Model shards do not match index")
    MODEL.mkdir(parents=True, exist_ok=True)
    size = 0
    for source_file in files:
        local = MODEL / source_file.name
        shutil.copyfile(source_file, local)
        size += wire.put(local, "model/" + local.name)
    report("baseline_rdma", files=len(files), shards=len(shards), bytes=size)
    serve_local(wire)
    ready.write_text("ready\n")
    transferred = set()
    layout_complete = False
    while True:
        for step in sorted(BROADCAST.glob("step_*"), key=lambda x: int(x.name[5:])):
            if step.name in transferred or not (step / ".finished").is_file():
                continue
            parts = sorted(f for f in step.rglob("*") if f.is_file())
            size = sum(wire.put(f, "weight/" + str(f.relative_to(BROADCAST))) for f in parts)
            if step.name == "step_0":
                wire.receive_sample(Message("live_r3"), "engine_r3_probe_rdma")
            with wire.lock:
                send_meta(wire.channel, Message("commit", path=step.name))
                verification = expect(wire.channel).digest
            if step.name != "step_0" and os.environ.get("PRL_EP_CHECK_RANKS") == "8" and not verification:
                raise ValueError(f"Missing expert verification for {step.name}")
            receipts = Path(os.environ["PRL_SYNC_RECEIPTS"])
            receipts.mkdir(exist_ok=True)
            (receipts / step.name).touch()
            transferred.add(step.name)
            report("weight_version_rdma", version=step.name, bytes=size, files=len(parts), expert_sha256=verification)
        if not layout_complete and transferred:
            layout_complete = engine_layout(wire)
        time.sleep(0.15)


def connect_peer(ip, port):
    deadline = time.monotonic() + 180
    while True:
        try:
            sock = socket.create_connection((ip, port), timeout=4)
            sock.settimeout(None)
            return sock
        except (ConnectionRefusedError, TimeoutError):
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def main():
    from prime_rl.utils.nccl import create_nccl_communicator

    parser = argparse.ArgumentParser()
    parser.add_argument("rank", type=int, choices=(0, 1))
    parser.add_argument("infer_ip")
    parser.add_argument("train_ip")
    parser.add_argument("ready", type=Path)
    args = parser.parse_args()
    if os.environ.get("NCCL_NET") != "IB" or os.environ.get("NCCL_IB_DISABLE") != "0":
        raise RuntimeError("RDMA requires NCCL_NET=IB and NCCL_IB_DISABLE=0")
    BROADCAST.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    comm = create_nccl_communicator(args.infer_ip, 19484, args.rank, 2, 0, 2400)
    if getattr(comm, "disabled", False):
        raise RuntimeError("NCCL communicator disabled")
    token = hmac.digest(os.environ.pop("PRL_ADMIN_TOKEN").encode(), b"prime-rl-4085-rdma", "sha256").hex()
    if args.rank == 0:
        with socket.socket() as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((args.infer_ip, 19486))
            server.listen(1)
            sock, peer = server.accept()
        if peer[0] != args.train_ip:
            raise ValueError("Unexpected transfer peer")
    else:
        sock = connect_peer(args.infer_ip, 19486)
    with sock, sock.makefile("rwb") as channel:
        wire = Wire(comm, args.rank, channel)
        if args.rank == 0:
            hello = read_meta(channel)
            if hello.op != "hello" or not hmac.compare_digest(hello.digest, token):
                raise ValueError("Invalid transfer peer")
            send_meta(channel, Message("ok"))
            receive_commands(wire, args.infer_ip)
        else:
            send_meta(channel, Message("hello", digest=token))
            expect(channel)
            publish(wire, args.ready, args.infer_ip)


if __name__ == "__main__":
    main()
