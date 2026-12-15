"""Rollout-side Mooncake publisher with a separate interpreter and registration lifetime."""

import mmap
import os
import secrets
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import msgspec

from prime_rl.transports.batch.types import SampleBody
from prime_rl.transports.r3p2p.runtime import Writer

_ERRORS = {cls.__name__: cls for cls in (ValueError, BufferError, KeyError, RuntimeError)}


class IsolatedWriter:
    """Keep only the detached sample, manifest and an opaque registration ID in the HTTP server."""

    def __init__(self, cfg):
        if not hasattr(os, "memfd_create"):
            raise RuntimeError("isolate_writer requires Linux memfd support")
        self.control, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with child:
            self.process = subprocess.Popen(
                [sys.executable, "-m", __name__, str(child.fileno())],
                pass_fds=(child.fileno(),),
                stdin=subprocess.PIPE,
            )
        try:
            with self.process.stdin as stream:
                stream.write(msgspec.msgpack.encode(cfg))
            self.control.settimeout(120)
            if self.control.recv(1) != b"+":
                raise RuntimeError("R3 writer failed to start")
            self.control.settimeout(None)
        except BaseException:
            self.close()
            raise

    def _call(self, op, key="", blob=b"", result_type=Any):
        # One atomic control packet per call. Separate return sockets let concurrent PUTs finish out of order.
        reader, reply = socket.socketpair()
        with reader:
            with reply, os.fdopen(os.memfd_create("prime-r3"), "wb") as shared:
                shared.write(blob)
                shared.flush()
                socket.send_fds(self.control, [f"{op}:{key}".encode()], [reply.fileno(), shared.fileno()])
            reader.settimeout(2400)
            with reader.makefile("rb") as stream:
                status = stream.read(1)
                if not status:
                    raise RuntimeError(f"R3 writer disconnected during {op}")
                if status == b"-":
                    kind, message = msgspec.msgpack.decode(stream.read())
                    raise _ERRORS.get(kind, RuntimeError)(message)
                return msgspec.msgpack.decode(stream.read(), type=result_type)

    def put_blob(self, blob):
        key = secrets.token_hex(16)
        manifest, detached = self._call("put", key, blob)
        return (key, manifest), detached

    def revise(self, entry, body):
        key, manifest = entry
        changes = msgspec.msgpack.encode((body.ref_logprobs, body.advantages))
        manifest["columns"] = self._call("revise", key, changes)

    def restore_columns(self, body, entry):
        return self._call("columns", entry[0], msgspec.msgpack.encode(body), SampleBody)

    def restore(self, body, entry):
        return self._call("restore", entry[0], msgspec.msgpack.encode(body), SampleBody)

    def release(self, key):
        self._call("release", key)

    def close(self):
        self.control.close()
        try:
            status = self.process.wait(timeout=90)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise
        if status:
            raise RuntimeError(f"R3 writer exited with status {status}")


def serve(control):
    writer = Writer(msgspec.msgpack.decode(sys.stdin.buffer.read()))
    live = {}

    def dispatch(op, key, shared):
        if op == "release":
            writer.release(live[key][0])
            del live[key]
            return None
        with mmap.mmap(shared.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if op == "put":
                entry, detached = writer.put_blob(data)
                live[key] = entry
                return entry[1], detached
            entry = live[key]
            if op == "revise":
                writer.revise_columns(entry, *msgspec.msgpack.decode(data))
                return entry[1]["columns"]
            body = msgspec.msgpack.decode(data, type=SampleBody)
            if op == "columns":
                return writer.restore_columns(body, entry)
            if op == "restore":
                return writer.restore(body, entry)
            raise ValueError(f"Unknown R3 operation {op}")

    def handle(command, reply_fd, data_fd):
        with socket.socket(fileno=reply_fd) as reply, os.fdopen(data_fd, "rb") as shared:
            op, key = command.decode().split(":", 1)
            try:
                result = msgspec.msgpack.encode(dispatch(op, key, shared))
                reply.sendall(b"+")
                reply.sendall(result)
            except Exception as error:
                if op == "put" and key in live:
                    writer.release(live.pop(key)[0])
                reply.sendall(b"-" + msgspec.msgpack.encode((type(error).__name__, str(error))))

    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="r3-ipc") as workers:
        control.sendall(b"+")
        while True:
            command, fds, _, _ = socket.recv_fds(control, 128, 2)
            if not command:
                break
            if len(fds) != 2:
                raise RuntimeError("Missing R3 reply or shared-memory descriptor")
            workers.submit(handle, command, *fds)

    # EOF also covers abrupt loss of the sample server while samples are still live.
    for pins, _ in live.values():
        writer.release(pins)
    writer.publisher.workers.shutdown()
    if writer.compressor and writer.compressor.pool:
        writer.compressor.pool.shutdown()
    pool = writer.publisher.pool
    pool.drain()
    if pool.used or any(pool.registration_bytes.values()) or writer.publisher.tickets:
        raise RuntimeError("R3 writer exited with live registrations")


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        serve(channel)
