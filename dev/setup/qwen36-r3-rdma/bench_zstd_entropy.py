"""Single-document CPU control to quantify sensitivity to synthetic ID patterns."""

import json

import numpy as np

from prime_rl.transports.r3p2p.layout import Layout
from prime_rl.transports.r3p2p.runtime import compress_frames, decode_frame
from prime_rl.transports.r3p2p.transport import blocks


def independent(n):
    # Reject all rows with repeated IDs. Keep accepted top-8 choices in their sampled order.
    data = np.empty((n * 40, 8), np.uint8)
    rng = np.random.default_rng(4085)
    offset = 0
    while offset < len(data):
        rows = rng.integers(0, 256, (1 << 18, 8), dtype=np.uint8)
        keep = (np.diff(np.sort(rows, axis=1), axis=1) != 0).all(axis=1)
        chosen = rows[keep][: len(data) - offset]
        data[offset : offset + len(chosen)] = chosen
        offset += len(chosen)
    return data.reshape(n, 40, 8)


def measure(data):
    sizes = {}
    for k in (2, 3, 4, 8, 16):
        layout = Layout(len(data), 40, 8, "uint8", 32, [list(range(40))], k)
        original = list(blocks(layout, ["train"]))
        buf, ranges = compress_frames(data, original)
        for (i, count, _), (j, n, _) in zip(ranges, original, strict=True):
            assert decode_frame(buf[i : i + count], n) == data.reshape(-1)[j : j + n].tobytes()
        sizes[k] = buf.nbytes
    return sizes


if __name__ == "__main__":
    n = 524288
    offsets = np.random.default_rng(4085).integers(0, 256, (n, 40, 1), dtype=np.uint8)
    print(
        json.dumps(
            dict(
                raw=n * 320,
                consecutive=measure(offsets + np.arange(8, dtype=np.uint8)),
                independent=measure(independent(n)),
            )
        )
    )
