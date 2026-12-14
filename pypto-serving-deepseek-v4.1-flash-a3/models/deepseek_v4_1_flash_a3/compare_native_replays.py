"""Check saved candidate and original full-vocabulary outputs without allocating A3 devices."""

import argparse
import json
from pathlib import Path

import torch

from .verify_long_context import compare_trace, load_reference


def compare_saved(original_dir, candidate_dir, length):
    original_path = original_dir / ("anchor-8k.pt" if length == 8192 else f"logits-{length}.pt")
    original = load_reference(original_path, {}, length=length)
    identity = {key: original["policy"][key] for key in
                ("checkpoint_identity", "input_sha256", "token_ids_sha256", "graph_geometry")}
    candidate = load_reference(candidate_dir / f"logits-{length}.pt", identity, length=length)
    rows = compare_trace(candidate["logits"], candidate["decode_input_ids"], original)
    for index, row in enumerate(rows):
        if row["same_history"]:
            row["different_values"] = int(torch.count_nonzero(candidate["logits"][index] != original["logits"][index]))
    comparable = [row for row in rows if row["same_history"]]
    return dict(passed=all(row["passed"] for row in rows), input_length=length,
                token_ids_sha256=identity["token_ids_sha256"], graph_geometry=identity["graph_geometry"],
                compared_steps=len(comparable), exact_steps=sum(row["different_values"] == 0 for row in comparable),
                greedy_matches=sum(row["token_id"] == row["reference_token_id"] for row in comparable),
                relative_l2_max=max(row["relative_l2"] for row in comparable),
                cosine_min=min(row["cosine"] for row in comparable),
                first_failed_step=next((i for i, row in enumerate(rows, 1) if not row["passed"]), None),
                original_tokens=original["token_ids"], candidate_tokens=candidate["token_ids"], steps=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = {length: compare_saved(args.original, args.candidate, length) for length in args.lengths}
    passed = all(case["passed"] for case in cases.values())
    with args.output.open("x") as output:
        json.dump(dict(passed=passed, cases=cases), output, indent=2, allow_nan=False)
        output.write("\n")
    if not passed:
        raise SystemExit(f"Original comparison failed. See {args.output}")


if __name__ == "__main__":
    main()
