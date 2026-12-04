import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description="Build a QNN composer or an exported MTP context on Linux")
    parser.add_argument("--sdk", type=Path, default=os.environ.get("QAIRT_SDK_ROOT"), required=not os.environ.get("QAIRT_SDK_ROOT"))
    parser.add_argument("--composer", type=Path, required=True)
    parser.add_argument("--build-composer", action="store_true")
    parser.add_argument("--graph-dir", type=Path)
    parser.add_argument("--soc", choices=("sm8650", "sm8850"), default="sm8650")
    parser.add_argument("--prefill32", action="store_true")
    arguments = parser.parse_args()
    sdk = arguments.sdk.resolve()
    binary_directory = sdk / "bin/x86_64-linux-clang"
    library_directory = sdk / "lib/x86_64-linux-clang"
    environment = {**os.environ, "QNN_SDK_ROOT": str(sdk),
                   "LD_LIBRARY_PATH": str(library_directory) + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
    composer = arguments.composer.resolve()
    if arguments.build_composer:
        composer.parent.mkdir(parents=True, exist_ok=True)
        output = composer.parent.parent
        subprocess.run([str(binary_directory / "qnn-model-lib-generator"), "-c",
                        str(Path(__file__).with_name("compose.cpp").resolve()),
                        "-l", "mtp_graph", "-t", "x86_64-linux-clang", "-o", str(output)],
                       env=environment, check=True)
        if not composer.is_file():
            raise FileNotFoundError("Use COMPOSER_ROOT/x86_64-linux-clang/libmtp_graph.so for --composer")
    if arguments.graph_dir is None:
        if not arguments.build_composer:
            parser.error("Specify --graph-dir or --build-composer")
        return
    directory = arguments.graph_dir.resolve()
    name = (directory / "graphs.txt").read_text().strip()
    if not name or len(name.splitlines()) != 1:
        raise ValueError("Expected one graph name")
    graph = {"graph_names": [name], "vtcm_mb": 8, "fp16_relaxed_precision": 1, "hvx_threads": 4}
    if arguments.prefill32:
        graph["O"] = 1
    soc_id, architecture = (57, "v75") if arguments.soc == "sm8650" else (87, "v81")
    htp = {"graphs": [graph], "devices": [{"soc_id": soc_id, "dsp_arch": architecture,
            "cores": [{"core_id": 0, "perf_profile": "burst"}]}]}
    (directory / "htp_config.json").write_text(json.dumps(htp, indent=2) + "\n")
    config = {"backend_extensions": {"shared_library_path": str(library_directory / "libQnnHtpNetRunExtensions.so"),
                                     "config_file_path": str(directory / "htp_config.json")}}
    (directory / "context_config.json").write_text(json.dumps(config, indent=2) + "\n")
    subprocess.run([str(binary_directory / "qnn-context-binary-generator"), "--model", str(composer),
                    "--backend", str(library_directory / "libQnnHtp.so"), "--config_file", str(directory / "context_config.json"),
                    "--output_dir", str(directory), "--binary_file", name],
                   env={**environment, "XBLAST_MTP_GRAPH_DIR": str(directory)}, check=True)


if __name__ == "__main__":
    main()
