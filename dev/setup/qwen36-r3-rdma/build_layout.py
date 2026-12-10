"""Record Qwen checkpoint coordinates in a disposable single-GPU vLLM engine."""

import json
import os
import sys
import time
from pathlib import Path

from vllm import LLM


def main():
    config = json.loads(Path(sys.argv[1]).read_text())["vllm"]
    if config["tensor_parallel_size"] != 1:
        raise ValueError("The Qwen layout builder requires TP=1")
    engine = LLM(
        model=config["model"],
        dtype="bfloat16",
        tensor_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=4,
        enforce_eager=True,
        gpu_memory_utilization=0.73,
        enable_prefix_caching=True,
        enable_return_routed_experts=True,
        limit_mm_per_prompt=config["limit_mm_per_prompt"],
        additional_config=config["additional_config"],
        worker_extension_cls="prime_rl.inference.vllm.worker.filesystem.FileSystemWeightUpdateWorker",
    )
    try:
        incoming = Path(os.environ["PRL_LOCAL_DIR"]) / "incoming" / "step_0"
        deadline = time.monotonic() + 750
        while not (incoming / "delta/manifest.json").is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("Trainer did not send its initial manifest over RDMA")
            time.sleep(1)
        coverage = engine.collective_rpc("record_qwen_layout", args=(str(incoming),), timeout=180)
        path = Path(os.environ["PRL_QWEN_BOOT_MAP"])
        print(
            json.dumps({"event": "isolated_layout_ready", "mapped_tensors": coverage, "bytes": path.stat().st_size}),
            flush=True,
        )
    finally:
        engine.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
