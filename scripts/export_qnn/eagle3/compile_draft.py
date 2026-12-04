import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description="Compile an EAGLE-3 step or KV-fill ONNX graph with QAIRT")
    parser.add_argument("onnx", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sdk", type=Path, default=os.environ.get("QAIRT_SDK_ROOT"), required=not os.environ.get("QAIRT_SDK_ROOT"))
    parser.add_argument("--soc", choices=("sm8650", "sm8850"), default="sm8650")
    arguments = parser.parse_args()
    sdk, source, destination = arguments.sdk.resolve(), arguments.onnx.resolve(), arguments.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    binary_directory = sdk / "bin/x86_64-linux-clang"
    library_directory = sdk / "lib/x86_64-linux-clang"
    environment = {**os.environ, "QNN_SDK_ROOT": str(sdk),
                   "LD_LIBRARY_PATH": str(library_directory) + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
    dlc = destination / (source.stem + ".dlc")
    subprocess.run([str(binary_directory / "qairt-converter"), "--input_network", str(source),
                    "--output_path", str(dlc), "--float_bitwidth", "16"], env=environment, check=True)
    soc_id, architecture = (57, "v75") if arguments.soc == "sm8650" else (87, "v81")
    htp = {"devices": [{"soc_id": soc_id, "dsp_arch": architecture, "cores": [{"core_id": 0}]}]}
    (destination / "htp.json").write_text(json.dumps(htp, indent=2) + "\n")
    backend = {"backend_extensions": {"shared_library_path": str(library_directory / "libQnnHtpNetRunExtensions.so"),
                                      "config_file_path": str(destination / "htp.json")}}
    (destination / "backend.json").write_text(json.dumps(backend, indent=2) + "\n")
    subprocess.run([str(binary_directory / "qnn-context-binary-generator"),
                    "--model", str(library_directory / "libQnnModelDlc.so"),
                    "--backend", str(library_directory / "libQnnHtp.so"),
                    "--dlc_path", str(dlc), "--binary_file", source.stem,
                    "--output_dir", str(destination), "--config_file", str(destination / "backend.json")],
                   env=environment, check=True)


if __name__ == "__main__":
    main()
