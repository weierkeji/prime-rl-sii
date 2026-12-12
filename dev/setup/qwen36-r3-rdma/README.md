# Qwen3.6-35B-A3B synchronous GRPO with R3 over RDMA

This directory reproduces the framework used by the `qwen36-35b-sync80k-r3-20-1210` run. One eight-H200 node samples with eight expert-parallel vLLM engines. A second eight-H200 node trains with EP8 and CP4. Each update consumes four groups of eight completions from one policy version. The next batch starts after all engines have applied the new version and the trainer has received the acknowledgement.

See [Mooncake R3 over P2P](MOONCAKE.md) for rank-local reads, multi-site staging and the four-host CPU benchmark.

## Prepare the runtime

The measured framework builds on the sparse weight implementation in [PrimeIntellect-ai/prime-rl#4085](https://github.com/PrimeIntellect-ai/prime-rl/pull/4085) at [`002983a2`](https://github.com/PrimeIntellect-ai/prime-rl/commit/002983a26bb17df41f620ce5286103b2e85a38f5). `prepare.sh` creates a detached worktree from the shared ancestor, applies the upstream patch followed by the measured Qwen, strict-sync and payload changes, and verifies the Git tree after each patch. The final framework tree is `a672b3a77af632ace6236d774a4f10f4751f434f`. In that worktree, `git diff --cached` shows the source changes against the ancestor.

Run these commands from the PR checkout, on a filesystem mounted at the same absolute path on both nodes. Choose a new directory for the runtime.

```bash
experiment=$(realpath dev/setup/qwen36-r3-rdma)
runtime=/shared/runtimes/qwen36-sync-r3
bash "$experiment/prepare.sh" "$runtime"
git -C "$runtime" -c 'url.https://github.com/.insteadOf=git@github.com:' submodule update --init --recursive
(cd "$runtime" && uv sync --locked --all-extras --all-packages)
```

The run uses Python 3.12, the CUDA/vLLM dependencies from the pinned runtime, the `i3_math` environment from the `prime-envs` submodule and the math data from `PrimeIntellect/INTELLECT-3-RL`. For the offline subprocess setup used in the experiment, apply the following patch once, provide the harness wheels on the inference node, and point `HF_HOME` to a populated dataset cache. The patched subprocess bootstrap uses `/usr/bin/python3.12`.

```bash
git -C "$runtime/deps/verifiers" apply "$experiment/patches/verifiers-offline.patch"
export PRL_SUBPROCESS_WHEELS=/path/to/harness-wheels
export HF_HOME=/path/to/huggingface-cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
```

## Launch the two roles

Use two dedicated hosts with NCCL IB/RoCE connectivity, a shared directory for run metadata and enough node-local `/dev/shm` space for the model and broadcasts on each host. The trainer reads the original Hugging Face checkpoint and distributes its files to inference over RDMA. Both roles use the same new `run_dir`. Set `PRL_NODE_IP` on each node if the first address from `hostname -I` is unsuitable. `NCCL_SOCKET_IFNAME` and `NCCL_IB_HCA` can be set for the local fabric.

```bash
# Set these paths in both shells.
experiment=/shared/prime-rl-sii/dev/setup/qwen36-r3-rdma
runtime=/shared/runtimes/qwen36-sync-r3
run_dir=/shared/runs/qwen36-sync-r3

# Inference and orchestrator node
bash "$experiment/run.sh" 0 "$runtime" "$run_dir"

# Trainer node, started concurrently
export PRL_MODEL_SOURCE=/path/to/Qwen3.6-35B-A3B
bash "$experiment/run.sh" 1 "$runtime" "$run_dir"
```

`run.sh` composes the pinned model and H200 recipes with the math and 80k overlays. The launcher checks the resolved settings, including GRPO, Muon, 81,920 completion tokens, an 83,968-token context and 20 optimizer steps. A two-rank relay carries sample bodies with routed-expert IDs from inference to the trainer, and carries the baseline and subsequent weight versions in the reverse direction. Small control messages and the trainer-local sample endpoint use TCP/HTTP.

## Inspect the measurements

| File relative to the shared run directory | Contents |
| --- | --- |
| `monitors/file/metrics.jsonl` | Trainer step, batch wait, load, forward/backward and weight-broadcast timers |
| `logs/latest/trainer.log` and `logs/latest/inference.log` | Delta encoding, publication, per-rank application and checksum timings |
| `logs/latest/sync-batches.jsonl` | Policy version, selected samples and in-flight work at each strict batch boundary |
| `logs/latest/final-policy.json` | Final policy verification after the target step completes |

The sibling directory `${run_dir}.rdma` holds `rdma.0.log` and `rdma.1.log`. The trainer relay records R3 receipts and acknowledged weight versions with byte counts. A weight acknowledgement includes inference-side application and verification. Differences between receipt timestamps measure a wall-clock window that includes work on both nodes.
