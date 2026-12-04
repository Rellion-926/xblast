# Artifact reproduction

This repository publishes the runtime and graph-preparation tools used by the paper. Model checkpoints, QNN SDK files, compiled contexts, and device-specific bundles remain external inputs. The commands below define the supported scope without embedding private experiment logs.

## Paper setup

- Snapdragon 8 Gen 3 (`SM8650`, Hexagon V75) and Snapdragon 8 Gen 5 (`SM8850`, Hexagon V81).
- Qualcomm QNN SDK 2.41; W4A16 LPBQ targets with FP16 activations and model-specific FP16 drafters.
- Qwen3-0.6B/1.7B for DFlash and EAGLE-3; Qwen3.5-0.8B/2B for MTP.
- S32 prefill and width-specific fixed verification graphs. Decode output cap is 128 tokens with EOS stop and deterministic decoding (`temperature=0`).

## Build and check

```sh
cmake -S . -B build-host -DXBLAST_BUILD_RUNTIME=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-host --parallel
ctest --test-dir build-host --output-on-failure
python3 -m pip install numpy
python3 -m unittest discover -s tests -p 'test_*.py'
```

For Android contexts, set `NDK_ROOT` and `QAIRT_SDK_ROOT`, then run `scripts/build_android.sh`. Graph generation and quantization are documented in [graphs](graphs.md). Store generated contexts outside the repository and record the model revision, SoC, graph width, quantization, and compiler version in the experiment record.

## Run an experiment

Prepare external JSONL requests with a `token_ids` array per record, using the target checkpoint's tokenizer and chat template. The [benchmark helpers](../scripts/benchmark/README.md) produce the two input-manifest formats and execute explicit cases through ADB:

```sh
python3 scripts/benchmark/prepare_manifest.py workload.jsonl artifacts/inputs \
  --device-dir /data/local/tmp/xblast/inputs
adb push artifacts/inputs /data/local/tmp/xblast/
python3 scripts/benchmark/run_device.py scripts/benchmark/mtp.example.json --dry-run
python3 scripts/benchmark/run_device.py scripts/benchmark/mtp.example.json --output artifacts/run-mtp
```

The example runs MTP-0.8B target-only and K=1 after deployment. Define additional cases with the arguments in [build and deploy](build_and_deploy.md); outputs go to a new local directory. Model preparation, prompt selection, temperature conditioning, and external pressure are explicit prerequisites, so this is not a claim of unattended reproduction of every paper table.

| Experiment | Cases and required inputs | Readout |
| --- | --- | --- |
| Throughput | Same-device S1 and DFlash K=4/6/8, EAGLE-3/MTP K=1/2/3; matching graph widths and identical prompts | Aggregate runtime decode time, output tokens, accepted/proposed tokens, verification rounds |
| Prefix reuse | Fresh and reused executions of the same query; saved 32-token boundaries, partial matches inside a chunk, and complete endpoints | TTFT, matched rows, target replay, draft fill calls; exclude initial snapshot capture from hit latency |
| Session reuse | Full recomputation versus continuation of the identical token history, including generated turns | TTFT of appended turns, retained rows, S32 and tail calls |
| Memory ladder | DFlash-0.6B, K=15, S32/S16/S1; independently releasable prefill and narrow target artifacts | L0–L4 DMA-BUF footprint, steady decode TPS, transition duration |
| Pressure response | Separate real 3072 MiB resident allocation; available-memory thresholds 3500/6500 MiB (single-request trace) and 3500/4150 MiB (`Elastic-Draft` continuous stream) | Device-time memory samples, action start/completion, output intervals |
| Sustained operation | Battery power, cooled idle baseline ≤35°C, S1/DFlash K6/EAGLE-3 K2 on Qwen3-0.6B and MTP K1 on Qwen3.5-0.8B | Matched 7.5-minute service TPS, shell temperature, relative current integral per token |

Reuse cases must run in one resident process to retain state; separate runner cases start fresh processes. Runtime logs identify whether restoration actually occurred. DFlash token events use `XBLAST_TOKEN_EVENTS=1`; memory snapshots use `XBLAST_RESOURCE_MEMORY=1`. Host-overhead ablations emit `[ablation-round]` records and support `XBLAST_ABLATION_STAGING=1`, `XBLAST_ABLATION_AUX_OFF=1`, `XBLAST_ABLATION_DRAFT_LINEAR=1`, `XBLAST_ABLATION_GDN_COPY=1`, and `XBLAST_ABLATION_IGNORE_EOS=1`. Sustained runs use `XBLAST_SUSTAINED_SECONDS` (with optional `XBLAST_SUSTAINED_DIR`, `XBLAST_SUSTAINED_WARMUP`, `XBLAST_SUSTAINED_NO_TOKENS`, and `XBLAST_SUSTAINED_IDLE_AFTER`). Keep staged operating-point measurements separate from the pressure trace. Continuous request streams retain prefill and use the paper's Elastic-Draft policy, rather than forcing the entire ladder at every request.

The external baseline revisions are llama.cpp `635cdd5` (Q4_0 targets) and MNN `36f8d1a` (INT4 group-64 targets), with their native V75/V81 backends and algorithm adaptations. These baseline forks and their model bundles are not included in this source distribution.

## Metrics

Decode TPS divides generated post-prefill tokens by aggregate decode wall time. TTFT includes prompt preparation and the first emitted token. The anchor-inclusive accepted length is:

```text
tau = (accepted_draft_tokens + verification_rounds) / verification_rounds
```

Compare each speculative path with its same-device, same-paradigm S1 target-only graph. For external runtimes, retain native quantization and disclose CPU participation, backend version, graph dispatch, and invalid or stalled configurations.

## Scope boundaries

The consolidated source has passed eight host C++ state tests, one MTP normalization regression, Android cross-compilation for four inference entry points, and MTP composer construction. Those checks do not rerun the complete device matrices. Historical paper numbers belong to their frozen experiment binaries. Resource experiments distinguish staged L0–L4 operating points from continuous pressure traces; 0.022 ms is the final draft-attachment boundary after background catch-up, not total reload time. Battery numbers are relative fuel-gauge readings because absolute current units were not independently calibrated.
