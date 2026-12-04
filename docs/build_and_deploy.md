# Build and deploy

## Build the runtime

Requirements: CMake 3.22+, a C++17 compiler, Android NDK with arm64-v8a support, and Qualcomm QAIRT/QNN SDK 2.41 (validated version: 2.41.0.251128). Obtain the SDK separately.

```sh
export NDK_ROOT=/path/to/android-ndk
export QAIRT_SDK_ROOT=/path/to/qairt
JOBS=8 bash scripts/build_android.sh
```

The build selects Android API 28, Release, and the static C++ runtime. `BUILD_DIR` overrides the output directory. `ANDROID_NDK_ROOT` is accepted as an alternative to `NDK_ROOT`.

| Executable | Target |
| --- | --- |
| `dflash-runtime` | Qwen3 DFlash and target-only |
| `xblast-eagle3` | Qwen3 EAGLE-3 chain and fixed-tree decoding |
| `xblast-mtp` | Qwen3.5-0.8B, hidden size 1024 |
| `xblast-mtp-2b` | Qwen3.5-2B, hidden size 2048 |

Host regression commands are in the [README](../README.md#quick-start). `XBLAST_FINE_GRAINED_KV_PROFILE=ON` enables per-layer KV timing when configuring CMake directly.

## Prepare and deploy assets

Follow [graph preparation](graphs.md) before deployment. Use separate contexts for **SM8650 / V75** and **SM8850 / V81**. Tensor schemas, feature taps, KV geometry, and quantization must match the selected runtime arguments.

Place the executable, contexts, checkpoint tokenizer/embeddings, and required SDK libraries in a device directory such as `/data/local/tmp/xblast`. A `lib/` subdirectory normally contains `libQnnHtp.so`, `libQnnSystem.so`, matching V75/V81 stubs and skeletons, and dependencies specified by Qualcomm. Copy those libraries from your licensed SDK installation.

Commands below run inside an Android shell from the deployment directory:

```sh
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
export ADSP_LIBRARY_PATH="$PWD/lib"
export XBLAST_MMAP_CONTEXT=1
export XBLAST_STOP_AT_EOS=1
```

## DFlash

Example: Qwen3-0.6B, K=6, S32 prefill and S7 verification. `target.bin` contains the requested target graphs. `prompts.manifest` lists one prompt-file path per line.

```sh
export DFLASH_ARENA_BACKEND=slot
export XBLAST_STATE_A=1 XBLAST_STATE_C=1
export DFLASH_DRAFT_KV_PERSISTENT=1
export DFLASH_DRAFT_KV_LAYOUT=ring DFLASH_TARGET_KV_LAYOUT=ring
./dflash-runtime \
  --target target.bin --draft draft-s7.bin \
  --embedding embedding.fp16.bin --tokenizer tokenizer.json \
  --target_layers 28 --draft_layers 5 --kv_heads 8 --head_dim 128 \
  --draft_hidden 1024 --target_hidden 5120 --target_kv_dtype uint16 \
  --context_len 1024 --prefill_seq 32 --verify_seq 7 --block 7 \
  --accept_topk 1 --max_new 128 --warmup_runs 0 --repeat 1 \
  --prompt_list prompts.manifest
```

`--accept_topk 1` selects greedy acceptance. For target-only, supply an S1 target and use `--target-only --verify_seq 1 --block 1`, omitting `--draft`. Qwen3-1.7B uses hidden size 2048 and five-tap feature width 10240. K=4/8 requires matching S5/S9 draft and target graphs. Token-file inputs use `XBLAST_RAW_TOKEN_LIST=1`.

## EAGLE-3

The target exports three feature taps. The drafter requires its matching vocabulary mapping and known-history KV-fill graph.

```sh
./xblast-eagle3 \
  --prefill target.bin --verify target.bin \
  --draft draft.bin --catchup catchup16.bin --mapping vocab.i32 \
  --embedding embedding.fp16.bin --tokenizer tokenizer.json \
  --manifest prompts.manifest --hidden 1024 \
  --prefill-width 32 --width 3 --candidates 2 --max-new 128 \
  --prefix 0 --target-slots 1 --draft-slots 1 --target-ring 0 --tree chain
```

Use hidden size 2048 for Qwen3-1.7B. `--raw-tokens 1` selects token-file inputs. K=1/2/3 requires S2/S3/S4 verification. `--tree siblings` and `--tree branch` are fixed S4 tree modes. Linear target KV is the default example; ring order can change finite-precision reductions.

## MTP

The model directory contains `mtp_target-s32.bin`, `mtp_target-s1.bin`, `mtp_target.bin` (S2), the required S3/S4 targets, `mtp_draft.bin`, `mtp_head.bin`, `mtp_catchup.bin`, `embedding.fp16`, and `tokenizer.json`. Its manifest contains one whitespace-separated token sequence per line.

```sh
./xblast-mtp model/ prompts.ids.manifest 128 fast-mtp \
  --optimized --ring prefill32 prefill2 --candidates 1 --catchup
```

Use `xblast-mtp-2b` for 2B. The same-model S1 baseline uses mode `s1` with `--optimized --ring prefill32 prefill2` and no draft options. K=2/3 requires S3/S4. V81 targets need the normalization rewrite in [graph preparation](graphs.md).

## Reuse and memory control

| Path | DFlash | EAGLE-3 | MTP |
| --- | --- | --- | --- |
| Prefix | `XBLAST_REQUEST_STATE=prefix` or `prefix-token`; `XBLAST_PREFIX_ROWS` | `--prefix N`, optionally `--prefix-token 1` | `--prefix N` or `--prefix-token N` |
| Session | `XBLAST_REQUEST_STATE=session` | `--session 1 --raw-tokens 1` | `--session` |
| S32 continuation | `XBLAST_SESSION_WIDE=1` | `XBLAST_SESSION_WIDE=1` | `XBLAST_SESSION_WIDE=1`; full chunks commit recurrent state |
| Release between requests | `--release-draft` | `--release-draft 1` | `--release-draft` |

Continuation inputs must include the prior generated conversation history. Decode-time policy uses `XBLAST_DECODE_MEMORY_LOW_MIB` and `XBLAST_DECODE_MEMORY_RECOVER_MIB`. DFlash's full ladder requires separate prefill/verify contexts plus `--target_narrow`; EAGLE-3 uses `--narrow`, and MTP needs its S1 context. DFlash enables asynchronous catch-up with `XBLAST_ASYNC_DRAFT_CATCHUP=1`. See [architecture](architecture.md) for lifetime and sharing constraints.
