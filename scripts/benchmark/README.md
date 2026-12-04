# Benchmark entry points

Use `prepare_manifest.py` to convert externally tokenized JSONL requests into both supported manifest formats. Each input record contains `{"token_ids": [...]}` after the chosen checkpoint's chat template has been applied. Prompt selection and tokenization remain explicit inputs.

```sh
python3 scripts/benchmark/prepare_manifest.py workload.jsonl artifacts/inputs \
  --device-dir /data/local/tmp/xblast/inputs
adb push artifacts/inputs /data/local/tmp/xblast/
python3 scripts/benchmark/run_device.py scripts/benchmark/mtp.example.json --dry-run
python3 scripts/benchmark/run_device.py scripts/benchmark/mtp.example.json --output artifacts/run-mtp
```

The example expects matching model assets and executables to be deployed first. DFlash and EAGLE-3 consume `paths.manifest` with raw-token input enabled; MTP consumes `tokens.manifest`. To run other algorithms or reuse cases, copy the JSON configuration outside the repository and use the executable arguments from [build and deploy](../../docs/build_and_deploy.md).

The runner executes cases sequentially, stops on a failed command, and saves the configuration, SoC, return codes, and stdout. It does not apply thermal controls or infer that a prefix hit occurred. Set `ANDROID_SERIAL` locally if multiple devices are connected; no serial is embedded in the configuration. The recorded host wall time includes startup and transport and must not be used as decode TPS.
