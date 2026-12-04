"""Convert externally prepared token sequences into runtime input manifests."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL records with a token_ids array")
    parser.add_argument("output", type=Path, help="New local input directory")
    parser.add_argument("--device-dir", required=True, help="Absolute destination on Android")
    args = parser.parse_args()
    if not args.device_dir.startswith("/") or any(c.isspace() for c in args.device_dir):
        parser.error("--device-dir must be an absolute path without whitespace")
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    for record in records:
        tokens = record.get("token_ids")
        if not isinstance(tokens, list) or not tokens or any(type(token) is not int or token < 0 for token in tokens):
            parser.error("Each record needs a nonempty array of nonnegative integer token_ids")
    if not records:
        parser.error("Input contains no requests")
    args.output.mkdir(parents=True, exist_ok=False)
    paths, sequences = [], []
    for index, record in enumerate(records):
        name = f"request-{index:04d}.ids"
        sequence = " ".join(map(str, record["token_ids"]))
        (args.output / name).write_text(sequence + "\n")
        paths.append(args.device_dir.rstrip("/") + "/" + name)
        sequences.append(sequence)
    (args.output / "paths.manifest").write_text("\n".join(paths) + "\n")
    (args.output / "tokens.manifest").write_text("\n".join(sequences) + "\n")
    print(f"Prepared {len(records)} requests in {args.output}")


if __name__ == "__main__":
    main()
