"""Run declared runtime cases on Android and keep logs outside the source tree."""

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON containing device_dir, env, and cases")
    parser.add_argument("--output", type=Path, help="New local results directory")
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    directory = config["device_dir"]
    if not isinstance(directory, str) or not directory.startswith("/"):
        parser.error("device_dir must be absolute")
    cases = config.get("cases", [])
    if not cases:
        parser.error("No cases supplied")
    commands = []
    names = set()
    for case in cases:
        name = case["name"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            parser.error("Case names must be unique and use letters, digits, underscores or hyphens")
        names.add(name)
        argv = case["argv"]
        if not argv or any(not isinstance(value, str) for value in argv):
            parser.error("argv must be a nonempty string array")
        environment = {**config.get("env", {}), **case.get("env", {})}
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) for key in environment):
            parser.error("Invalid environment variable name")
        command = "cd " + shlex.quote(directory) + " && exec env "
        command += shlex.join([f"{key}={value}" for key, value in environment.items()] + argv)
        commands.append((name, command))
    if args.dry_run:
        for name, command in commands:
            print(name + ": " + command)
        return
    if args.output is None:
        parser.error("--output is required unless --dry-run is used")
    args.output.mkdir(parents=True, exist_ok=False)
    adb = [args.adb]
    subprocess.run(adb + ["get-state"], check=True, capture_output=True)
    soc = subprocess.check_output(adb + ["shell", "getprop ro.soc.model"], text=True).strip()
    results = {"soc": soc, "config": config, "cases": []}
    (args.output / "run.json").write_text(json.dumps(results, indent=2) + "\n")
    for name, command in commands:
        print(f"Running {name}", flush=True)
        started = time.monotonic()
        with (args.output / f"{name}.log").open("w") as log:
            completed = subprocess.run(adb + ["shell", command], stdout=log, stderr=subprocess.STDOUT)
        record = {"name": name, "returncode": completed.returncode,
                  "host_wall_seconds": time.monotonic() - started, "log": name + ".log"}
        results["cases"].append(record)
        (args.output / "run.json").write_text(json.dumps(results, indent=2) + "\n")
        if completed.returncode:
            raise SystemExit(f"{name} failed; inspect {args.output / (name + '.log')}")
    print(f"Completed {len(commands)} cases; use runtime decode timers, not host_wall_seconds, for TPS.")


if __name__ == "__main__":
    main()
