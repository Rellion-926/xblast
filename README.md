# xBlast

**Accelerating LLM Inference on Mobile NPUs with Static-Graph Speculative Decoding**

xBlast is an on-device LLM inference runtime that manages dynamic speculative state around ahead-of-time compiled NPU graphs. It supports **DFlash, EAGLE-3, and MTP** through a shared runtime for persistent state, prefix/session reuse, and memory-aware reclamation.

[Build and deploy](docs/build_and_deploy.md) · [Reproduce experiments](docs/artifact_reproduction.md) · [Prepare QNN graphs](docs/graphs.md) · [Runtime architecture](docs/architecture.md)

## System overview

![xBlast architecture](docs/assets/system-overview.png)

*Algorithm adapters, persistent registered state, and request execution (paper Figure 3).*

- **Incremental state management.** Persistent DMA-BUF arenas and registered slots avoid repeated allocation and registration. Layout-aware ring/span updates commit accepted KV rows in place. Target features, RoPE inputs, and masks reuse prepared storage.
- **Prefix and session reuse.** Coupled target–drafter snapshots restore reusable prefix state. Resident sessions consume appended input and preserve prior conversation state to reduce time to first token (TTFT).
- **Memory-aware reclamation.** An L0–L4 controller observes available memory between decode rounds. It reclaims optional snapshots, cold prefill graphs, and the drafter before switching to a single-row target. Background release, reload, and draft catch-up overlap with active decoding.

![Shared prefill and verification bindings with layout-aware KV updates](docs/assets/kv-state-management.png)

*Shared cache bindings across static graph contexts and layout-aware ring/span KV commits (paper Figure 4).*

## Results from the paper

The evaluation uses **Snapdragon 8 Gen 3 (SM8650, Hexagon V75)** and **Snapdragon 8 Gen 5 (SM8850, Hexagon V81)** with **Qualcomm QNN SDK 2.41**. Targets use **W4A16 LPBQ**: 4-bit weights, block-16 scales, and FP16 activations. Prefill uses 32-token chunks. Throughput results cover GSM8K, MMLU, and MT-Bench.

| Measurement | Result | Scope |
| --- | --- | --- |
| DFlash suite-wide speedup | **1.48–1.67×** | Qwen3-0.6B/1.7B, both SoCs; same-device target-only baseline |
| DFlash peak on 8 Gen 3 | **97.15 tokens/s · 2.14×** | Qwen3-0.6B, GSM8K, K=6 |
| DFlash peak on 8 Gen 5 | **134.75 tokens/s · 1.76×** | Qwen3-0.6B, GSM8K, K=6 |
| EAGLE-3 speedup | **1.16–1.46×** | Qwen3-0.6B/1.7B, per-workload best tested K |
| Cross-framework speculative throughput | **2.9–5.5×** | Suite-wide Qwen3 comparison with valid llama.cpp/MNN Hexagon configurations |
| Full-window CPU state-maintenance overhead | **94.6–96.6% lower** | Three adapters, 8 Gen 3 |
| Multi-turn TTFT | **67.7–78.4% lower** | Session continuation versus full recomputation, 8 Gen 3 |
| Maximum staged DMA-BUF reclamation | **1179.46 MiB · 56.9%** | L0 → L4, DFlash/Qwen3-0.6B, 8 Gen 3 |
| DMA-BUF reclaimed during continuous serving | **262.05 MiB** | Asynchronous drafter release with prefill retained |
| Final attachment after asynchronous draft catch-up | **0.022 ms** | Attachment boundary, not total reload or catch-up time |

Suite-wide throughput pools tokens and decode time across workloads. Speedups use the corresponding same-device, same-paradigm target-only graph. External engines use their native quantization; the stalled V81 llama.cpp DFlash port is excluded from the valid-baseline speedup range. Detailed configurations and metric definitions are in the [reproduction guide](docs/artifact_reproduction.md).

![Full-window CPU state-management overhead ablation](docs/assets/host-overhead.png)

*Per-round CPU state-management overhead at full 1024-token context window on Snapdragon 8 Gen 3 (paper Figure 7).*

## Algorithm adapters

| Adapter | Evaluated targets | Draft generation | Model-specific state |
| --- | --- | --- | --- |
| DFlash | Qwen3-0.6B / 1.7B | Parallel block diffusion; K=4, 6, 8 | Target features and incremental draft KV |
| EAGLE-3 | Qwen3-0.6B / 1.7B | Recursive chains; K=1, 2, 3 | Provisional KV rollback and accepted-history filling |
| MTP | Qwen3.5-0.8B / 2B | Native MTP heads; K=1, 2, 3 | Attention KV, convolution state, and Gated DeltaNet recurrent state |

MTP uses buffer rebinding for matching recurrent-state buffers and copies when rebinding is unavailable. EAGLE-3 also implements fixed S4 trees; the main throughput evaluation uses chains. MTP speedups depend on target size and hardware, so support does not imply a speedup in every configuration.

## Memory reclamation and recovery

Under 3 GiB external memory pressure, the full ladder releases cold prefill before the drafter. Active request streams retain prefill and use drafter elasticity. Asynchronous work overlaps target decoding; the emergency switch to the single-row target still incurs a synchronous transition. The 0.022 ms result measures the final attachment after background catch-up has completed.

![Memory-aware resource control across L0-L4 and 3 GiB pressure](docs/assets/memory-reclaim.png)

*Staged L0–L4 DMA-BUF footprint, steady decode throughput, and 3 GiB pressure response on Snapdragon 8 Gen 3 (paper Figure 8).*

## Sustained inference

Over the matched 7.5-minute steady window on Qwen3-0.6B, DFlash and EAGLE-3 sustain **64.31** and **53.64 service tokens/s**, versus **38.56** for the S1 target. Their integrated fuel-gauge current per token is **19.8%** and **20.7% lower**, respectively. These are relative battery-discharge measurements; the device counters are not calibrated for absolute power. Extended DFlash operation reaches the chassis thermal limit at about 9.5 minutes.

![Sustained 30 s service throughput and front-shell temperature on battery](docs/assets/sustained-thermal.png)

*Sustained battery-powered service throughput and front-shell temperature trajectory on Snapdragon 8 Gen 3 (paper Figure 9).*

## Quick start

Install CMake 3.22+, an Android NDK, and Qualcomm QAIRT/QNN SDK 2.41 separately, then build:

```sh
git clone https://github.com/Rellion-926/xblast.git
cd xblast
export NDK_ROOT=/path/to/android-ndk
export QAIRT_SDK_ROOT=/path/to/qairt
bash scripts/build_android.sh
```

This produces `dflash-runtime`, `xblast-eagle3`, `xblast-mtp` (0.8B), and `xblast-mtp-2b` (2B). Prepare matching model weights and SoC-specific contexts with the [graph tools](docs/graphs.md), then follow [deployment and execution](docs/build_and_deploy.md). Qwen3 graph generation requires compatible external MLLM QNN AOT extensions; the standalone runtime does not depend on MLLM.

Host state tests need no QNN SDK or phone:

```sh
cmake -S . -B build-host -DXBLAST_BUILD_RUNTIME=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-host --parallel
ctest --test-dir build-host --output-on-failure
python3 -m pip install numpy
python3 -m unittest discover -s tests -p 'test_*.py'
```

## Repository layout

```text
include/dflash/          Shared runtime interfaces (historical namespace retained)
src/runtime/            Storage, QNN bindings, KV updates, and request resources
src/adapters/           DFlash, EAGLE-3, and MTP entry points
scripts/export_qnn/     Graph export, quantization, and compilation tools
scripts/benchmark/      Device runner and workload manifest preparation
configs/models/         Model geometry for graph preparation
tests/                  State and normalization regressions
docs/assets/            Paper architecture and evaluation figures (PNG)
docs/                   Build, reproduction, graph, and architecture guides
third_party/            Minimal vendored dependency headers
```

This source distribution excludes model assets, compiled contexts, SDK binaries, experiment logs, and manuscript working files. Historical results use their frozen experiment binaries; reorganizing the source does not constitute a new device evaluation. The existing `v0.1.0` release is the legacy DFlash package. No project-level license is assigned; third-party terms remain in [THIRD_PARTY.md](THIRD_PARTY.md).
