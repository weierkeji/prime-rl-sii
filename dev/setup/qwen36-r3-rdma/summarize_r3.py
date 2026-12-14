"""Validate four-document receipts and export only aggregate measurements."""

import argparse
import json
from pathlib import Path


def summarize(folder):
    def get(name):
        return json.loads((folder / name).read_text())

    info = get("summary.json")
    cp = info["cp"]
    hosts = ["train", "train1", "train2", "train3"] if cp == 32 else ["train"]
    writers = ["local", "fast", "slow"]
    assert not list(folder.glob("*.failed"))
    assert info["samples"] == info["micro_batches"] * info["docs_per_batch"] == 512
    assert info["docs_per_batch"] == 4 and info["micro_batches"] == 128
    assert sum(get(f"{s}.ready") for s in writers) == info["samples"]
    assert info["storage_chunks"] == max(1, cp * info["chunks_per_cp"]) * info["samples"]
    expected = info["total_tokens"] * 320
    exits = {s: get(f"{s}.exit") for s in hosts + writers}
    assert all(receipt["live"] == 0 for receipt in exits.values())
    staged = sum(sum(exits[s]["bytes"].values()) for s in writers)
    registered = sum(get(f"{s}.pool")["registered_bytes"] for s in writers)
    zstd = info.get("compression") == "zstd"
    encoded = info.get("encoded_bytes", expected)
    assert registered == encoded + staged
    if zstd:
        info["compression_cpu_seconds"] = sum(get(f"{s}.writer")["compression_cpu"] for s in writers)
    info.pop("start")
    info.pop("tokens")
    info.update(
        r3_bytes=expected,
        staged_bytes=staged,
        registered_bytes=registered,
        registrations=sum(get(f"{s}.pool")["registrations"] for s in writers),
        writer_cpu_seconds=sum(get(f"{s}.writer")["cpu_seconds"] for s in writers),
        live_bytes_after_cleanup=0,
    )
    whole = sum(info.pop("whole_bytes_by_rank"))
    zigzag = sum(info.pop("zigzag_bytes_by_rank"))
    unchunked = info["chunks_per_cp"] == 0
    if unchunked:
        assert zigzag == cp * encoded
    else:
        assert (zigzag == encoded) == (info["chunks_per_cp"] % 2 == 0)
    if zstd:
        required = {"routed": whole, "zigzag": zigzag}
        if info["chunks_per_cp"] == 2:
            required["direct"] = whole
    else:
        required = {"routed": expected, "zigzag": expected, "whole": whole}
        if info["chunks_per_cp"] == 2:
            required.update(direct=expected, **{"placed-full": cp * expected})
        if info["chunks_per_cp"] == 3:
            required["whole-zigzag"] = zigzag
    measurements = {}
    for name, size in required.items():
        result = get(f"{name}.json")
        assert result["mode"] == name
        assert sum(result["read_bytes"].values()) == size
        assert result["verified"] == cp * info["micro_batches"] * (8 if "zigzag" in name else 1)
        if zstd:
            assert result["requests"]["decode_cpu"] > 0
        if name in ("routed", "whole"):
            if unchunked:
                assert result["requests"]["regions"] == info["samples"] + (cp - 1) * info["micro_batches"]
            else:
                assert result["requests"]["regions"] == info["storage_chunks"] + info["shared_storage_chunks"]
        measurements[name] = {k: v for k, v in result.items() if k not in ("mode", "start", "finish")}
    assert sum(sum(exits[s]["bytes"].values()) for s in hosts) == sum(required.values())
    info["modes"] = measurements
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    results = {}
    for folder in args.folders:
        row = summarize(folder)
        group = results.setdefault(row["cp"], {})
        assert all(r["plan_sha256"] == row["plan_sha256"] for r in group.values())
        assert row["chunks_per_cp"] not in group
        group[row["chunks_per_cp"]] = row
    print(json.dumps(results, indent=2))
