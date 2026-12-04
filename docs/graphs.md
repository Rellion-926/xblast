# Preparing static graphs

Graph preparation is separate from the Android runtime build. The runtime consumes compiled contexts with specific named inputs/outputs; it does not compile arbitrary Hugging Face models on the phone. Download target and drafter weights separately and record their revisions. Match tokenizer, embedding, feature taps, cache geometry, quantization, and target SoC.

## Qwen3 target and DFlash

`scripts/export_qnn/qwen3/` contains the target compiler, feature-tap model definition, extended RoPE table helper, and DFlash compiler used by the experiment toolchain. They depend on a **compatible MLLM QNN AOT backend** exposing `SegmentedAttentionLayers.hpp`, `QnnWrappersAPI.hpp`, the AOT passes, and the stock `modeling_qwen_qnn_aot_sha.hpp`. That external backend and its built libraries are not vendored here. A stock upstream checkout is not assumed to provide all these extensions. This dependency affects Qwen3 graph generation, not the standalone runtime or host tests.

Model configurations are in `configs/models/`. The Qwen3 targets use W4A16 LPBQ with block-16 scales. Target compiler flags include `--verify_seqs`, `--kv_uint16_cache`, `--packed_hidden_output`, `--packed_hidden_fp16`, `--packed_hidden_no_view`, and `--packed_hidden_tap_limit`.

| Family | Target tap IDs configured at compile time | Packed tap count | Main verification widths |
| --- | --- | ---: | --- |
| DFlash | `DFLASH_TARGET_TAP_IDS=1,7,13,19,25` | 5 | S1, S5, S7, S9 |
| EAGLE-3 | `DFLASH_TARGET_TAP_IDS=1,13,24,25,26` | 3 | S1, S2, S3, S4 |

The EAGLE-3 compiler uses the first three configured taps for its packed output. Preserve the checkpoint's trained feature convention. `XBLAST_EAGLE_ROPE_ROWS=4096` extends compiled target RoPE tables; ensure the resulting table covers every executed row, including the last verification block.

DFlash compiler definitions must match the selected export: `DFLASH_BLOCK=K+1`, hidden size 1024/2048, target feature size 5120/10240, intermediate size 3072/6144, 16 draft heads, 8 KV heads and vocabulary 151936. Export the FP16 backbone with an INT4 LPBQ LM head using its corresponding weight files. Increasing the input's valid row count does not resize a compiled graph.

## EAGLE-3 step and KV-fill graphs

Install NumPy, PyTorch, ONNX and safetensors in an export environment compatible with your QAIRT converter. The checkpoint must contain the EAGLE-3 feature projection, draft layer, output head and vocabulary mapping tensors.

```sh
python3 scripts/export_qnn/eagle3/export_draft.py checkpoint.safetensors artifacts/eagle/eagle.onnx --capacity 256
python3 scripts/export_qnn/eagle3/export_draft.py checkpoint.safetensors artifacts/eagle/catchup16.onnx --capacity 256 --catchup-width 16
python3 scripts/export_qnn/eagle3/compile_draft.py artifacts/eagle/eagle.onnx artifacts/eagle/step --soc sm8650
python3 scripts/export_qnn/eagle3/compile_draft.py artifacts/eagle/catchup16.onnx artifacts/eagle/fill --soc sm8650
```

Set `QAIRT_SDK_ROOT` before compiling; use `--soc sm8850` for V81. The exporter also writes `vocab.i32` and a reference fixture. Keep those paired with the draft weights. The KV-fill graph projects already known token/feature rows; it is not a multi-token prediction graph. Its width is independent of chain proposal count K.

## Qwen3.5 MTP and GDN

The MTP toolchain lowers attention, convolution, recurrent GDN updates, normalization, and projections into explicit QNN graph operations. It exports accepted-boundary recurrent states for verification. S32 prefill exports only its final recurrent state.

Install NumPy, safetensors, PyTorch and a Transformers version providing `transformers.models.qwen3_5`. Calibration uses fixed local prompts and requires the reference model to load correctly. Targets may use their own MTP weights or a separate checkpoint via `--draft`.

```sh
python3 scripts/export_qnn/mtp/calibrate_int4.py --target checkpoints/Qwen3.5-0.8B --output artifacts/ranges --device cuda:0
python3 scripts/export_qnn/mtp/export_qwen35.py --target checkpoints/Qwen3.5-0.8B \
  --output artifacts/mtp-s2 --parts target head draft catchup --width 2 --past 1024 \
  --int4-ranges artifacts/ranges/ranges.json
python3 scripts/export_qnn/mtp/export_qwen35.py --target checkpoints/Qwen3.5-0.8B \
  --output artifacts/mtp-s32 --parts target --width 32 --past 1024 \
  --int4-ranges artifacts/ranges/ranges.json
```

Repeat target export for widths 1, 3 and 4 if required. The exporter writes graph text and `weights.bin`; embedding/tokenizer assets must be extracted from the same target checkpoint separately. Do not omit `--int4-ranges` and label the resulting FP16 export as INT4.

Build the composer and contexts on an x86-64 Linux QAIRT host:

```sh
python3 scripts/export_qnn/mtp/build_context.py --composer artifacts/composer/x86_64-linux-clang/libmtp_graph.so --build-composer
python3 scripts/export_qnn/mtp/build_context.py --composer artifacts/composer/x86_64-linux-clang/libmtp_graph.so \
  --graph-dir artifacts/mtp-s2/target --soc sm8650
python3 scripts/export_qnn/mtp/build_context.py --composer artifacts/composer/x86_64-linux-clang/libmtp_graph.so \
  --graph-dir artifacts/mtp-s32/target --soc sm8650 --prefill32
```

Compile the other exported part directories the same way. Rename/copy target binaries into the filename convention in [deployment](build_and_deploy.md); the graph's internal name remains `mtp_target`.

### V81 normalization repair

The evaluated 8 Gen 5 target uses the GDN output-normalization rewrite in `stabilize_mtp_norm.py`. It rescales the input and moves epsilon before reduction to avoid the observed small-value numerical problem, preserving the original weight bytes and graph I/O schema.

```sh
python3 scripts/export_qnn/mtp/stabilize_mtp_norm.py artifacts/mtp-s2/target artifacts/mtp-s2-v81/target --name mtp_target
python3 scripts/export_qnn/mtp/build_context.py --composer artifacts/composer/x86_64-linux-clang/libmtp_graph.so \
  --graph-dir artifacts/mtp-s2-v81/target --soc sm8850
```

Apply this to each V81 target width, including S32 (pass `--prefill32` when compiling that width). Verify graph I/O schemas and output quality before performance measurement; successful context loading alone is insufficient.
