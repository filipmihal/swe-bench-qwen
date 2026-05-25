#!/usr/bin/env python3
"""
Stitch multiple chunked SWE-bench panel runs into a single final score.

When you run SWE-bench Verified in chunks (e.g. 10× 50-instance slices to keep
docker disk under control), each chunk produces its own preds.json and its
own aggregate eval report. This script merges them.

The merge is pure JSON arithmetic — chunk-level evals are already
authoritative, so summing the counts and unioning the ID lists gives exactly
the same answer as running the eval harness once on the combined preds.json.

Usage:
    # explicit list of panel directories
    ./stitch_chunks.py runs/panel_50_*_chunk0_*/ runs/panel_50_*_chunk1_*/ ... -o full_500/

    # glob (most common — match by panel-dir naming convention)
    ./stitch_chunks.py "runs/panel_50_*_thinking_preserve_chunk*" -o full_500_thinking_preserve/

Output (in -o directory):
    preds.json          all 500 predictions (one entry per instance_id)
    aggregate.json      merged aggregate (counts + ID lists)
    summary.txt         human-readable score breakdown

Optional --verify flag re-runs the eval harness against the merged preds.json
as a sanity check. The numbers should be identical (verifies no instance is
double-counted, no eval cache drift).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


REPORT_NAME_RE = re.compile(
    r"^hosted_vllm__.+\.panel-\d+-.+-(\d{8}_\d{6})\.json$"
)


def find_aggregate_for_panel(panel_dir: Path, search_root: Path) -> Path | None:
    """Find the aggregate report file matching a panel dir's timestamp.

    Panel dirs are named like panel_50_<tag>_<stamp>; aggregate reports are
    named like hosted_vllm__*.panel-50-<tag>-<stamp>.json. We match on the
    trailing timestamp.
    """
    m = re.search(r"(\d{8}_\d{6})$", panel_dir.name)
    if not m:
        return None
    stamp = m.group(1)
    matches = list(search_root.glob(f"hosted_vllm__*.panel-*-{stamp}.json"))
    if not matches:
        return None
    if len(matches) > 1:
        print(f"  WARNING: multiple aggregate reports match stamp {stamp}; using first", file=sys.stderr)
    return matches[0]


def merge_chunks(panels: list[Path], search_root: Path) -> tuple[dict, dict]:
    """Return (merged_preds_dict, merged_aggregate_dict)."""
    merged_preds: dict[str, dict] = {}
    merged_agg = {
        "total_instances": 500,         # dataset size, unchanged
        "submitted_instances": 0,
        "completed_instances": 0,
        "resolved_instances": 0,
        "unresolved_instances": 0,
        "empty_patch_instances": 0,
        "error_instances": 0,
        "submitted_ids": [],
        "completed_ids": [],
        "resolved_ids": [],
        "unresolved_ids": [],
        "empty_patch_ids": [],
        "error_ids": [],
        "incomplete_ids": [],
        "schema_version": 2,
    }
    # Sets to dedupe and detect collisions
    seen_pred_ids: set[str] = set()
    overlap_warnings: list[str] = []

    for panel in panels:
        preds_path = panel / "preds.json"
        if not preds_path.exists():
            print(f"  WARNING: no preds.json in {panel} — skipping chunk", file=sys.stderr)
            continue
        chunk_preds = json.loads(preds_path.read_text())

        agg_path = find_aggregate_for_panel(panel, search_root)
        if not agg_path:
            print(f"  WARNING: no aggregate report for {panel.name} — skipping chunk", file=sys.stderr)
            continue
        chunk_agg = json.loads(agg_path.read_text())

        # Check for instance-ID collisions between chunks
        new_ids = set(chunk_preds) - seen_pred_ids
        collisions = set(chunk_preds) & seen_pred_ids
        if collisions:
            overlap_warnings.append(
                f"{panel.name}: {len(collisions)} duplicate instance(s) "
                f"already seen in earlier chunks (sample: {sorted(collisions)[:3]})"
            )
        for inst in new_ids:
            merged_preds[inst] = chunk_preds[inst]
            seen_pred_ids.add(inst)

        # Sum counts (only counting newly-introduced instances to be safe)
        # — for cleanly-chunked runs there are no overlaps, so this == chunk's full counts.
        def new_only(id_list: list[str]) -> list[str]:
            return [i for i in id_list if i in new_ids]

        sub = new_only(chunk_agg.get("submitted_ids", []))
        done = new_only(chunk_agg.get("completed_ids", []))
        res = new_only(chunk_agg.get("resolved_ids", []))
        unr = new_only(chunk_agg.get("unresolved_ids", []))
        emp = new_only(chunk_agg.get("empty_patch_ids", []))
        err = new_only(chunk_agg.get("error_ids", []))

        merged_agg["submitted_instances"] += len(sub)
        merged_agg["completed_instances"] += len(done)
        merged_agg["resolved_instances"]  += len(res)
        merged_agg["unresolved_instances"]+= len(unr)
        merged_agg["empty_patch_instances"]+= len(emp)
        merged_agg["error_instances"]     += len(err)

        merged_agg["submitted_ids"]   += sub
        merged_agg["completed_ids"]   += done
        merged_agg["resolved_ids"]    += res
        merged_agg["unresolved_ids"] += unr
        merged_agg["empty_patch_ids"]+= emp
        merged_agg["error_ids"]      += err

        print(f"  + {panel.name}: +{len(new_ids)} new, "
              f"+{len(res)} resolved (from this chunk)", file=sys.stderr)

    # incomplete_ids = total dataset minus what we submitted
    # (we don't have the full 500 instance-IDs locally, but the harness
    # writes them in each chunk's incomplete_ids. Use the most permissive set:
    # all instance-IDs not in our submitted_ids, computed from the chunks
    # that reported them.)
    # For a clean 10-chunk run covering all 500, this should be empty.
    all_known_ids: set[str] = set(merged_agg["submitted_ids"])
    for panel in panels:
        agg_path = find_aggregate_for_panel(panel, search_root)
        if agg_path:
            chunk_agg = json.loads(agg_path.read_text())
            all_known_ids |= set(chunk_agg.get("incomplete_ids", [])) | set(chunk_agg.get("submitted_ids", []))
    merged_agg["incomplete_ids"] = sorted(all_known_ids - set(merged_agg["submitted_ids"]))

    # Sort all ID lists for determinism / diffability
    for key in ("submitted_ids", "completed_ids", "resolved_ids",
                "unresolved_ids", "empty_patch_ids", "error_ids", "incomplete_ids"):
        merged_agg[key] = sorted(merged_agg[key])

    if overlap_warnings:
        print("\nOVERLAP WARNINGS:", file=sys.stderr)
        for w in overlap_warnings:
            print(f"  {w}", file=sys.stderr)

    return merged_preds, merged_agg


def write_summary(merged_agg: dict, out_path: Path):
    a = merged_agg
    pct_sub = 100 * a["resolved_instances"] / a["submitted_instances"] if a["submitted_instances"] else 0
    pct_done = 100 * a["resolved_instances"] / a["completed_instances"] if a["completed_instances"] else 0
    pct_dataset = 100 * a["resolved_instances"] / a["total_instances"] if a["total_instances"] else 0

    lines = [
        "SWE-bench Verified — stitched results",
        "=" * 50,
        f"Dataset size:           {a['total_instances']:>3}",
        f"Submitted (ours):       {a['submitted_instances']:>3}",
        f"Completed evaluation:   {a['completed_instances']:>3}",
        f"Resolved (PASS):        {a['resolved_instances']:>3}",
        f"Unresolved (FAIL):      {a['unresolved_instances']:>3}",
        f"Empty patch:            {a['empty_patch_instances']:>3}",
        f"Error (eval crashed):   {a['error_instances']:>3}",
        f"Incomplete (not run):   {len(a['incomplete_ids']):>3}",
        "",
        "Pass rates:",
        f"  resolved / submitted:      {pct_sub:5.2f}%",
        f"  resolved / completed:      {pct_done:5.2f}%",
        f"  resolved / full Verified:  {pct_dataset:5.2f}%   ← the headline number for SWE-bench leaderboard",
        "",
    ]
    txt = "\n".join(lines)
    out_path.write_text(txt)
    return txt


def maybe_reverify(merged_preds: dict, output_dir: Path, dataset: str):
    """Re-run swebench harness against the merged preds.json. Should produce
    identical numbers to merged_agg; differences indicate eval-cache drift or
    a stale chunk report."""
    preds_path = output_dir / "preds.json"
    run_id = f"verify-stitched-{output_dir.name}"
    print(f"\nRe-running eval harness for sanity check (run_id={run_id}) ...", file=sys.stderr)
    cmd = [
        "docker", "compose", "exec", "-T", "agent", "bash", "-c",
        f"cd /work && python -m swebench.harness.run_evaluation "
        f"--dataset_name {dataset} "
        f"--predictions_path /work/{preds_path.relative_to(Path(__file__).parent)} "
        f"--max_workers 4 "
        f"--run_id {run_id}",
    ]
    subprocess.run(cmd, check=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("panels", nargs="+",
                    help="panel directories OR a single glob pattern (quoted)")
    ap.add_argument("-o", "--output", type=Path, required=True,
                    help="output directory")
    ap.add_argument("--search-root", type=Path, default=Path(__file__).parent,
                    help="where to look for aggregate report JSONs (default: script dir)")
    ap.add_argument("--verify", action="store_true",
                    help="re-run eval harness on merged preds as sanity check")
    ap.add_argument("--dataset", default="princeton-nlp/SWE-bench_Verified",
                    help="dataset name for --verify (default: princeton-nlp/SWE-bench_Verified)")
    args = ap.parse_args()

    # Expand globs if passed as a single arg
    panels: list[Path] = []
    for p in args.panels:
        if any(ch in p for ch in "*?["):
            for match in sorted(glob.glob(p)):
                panels.append(Path(match))
        else:
            panels.append(Path(p))
    panels = [p.resolve() for p in panels if p.is_dir()]

    if not panels:
        print("ERROR: no panel directories found", file=sys.stderr)
        sys.exit(2)

    print(f"Stitching {len(panels)} chunk(s):", file=sys.stderr)
    for p in panels:
        print(f"  - {p.name}", file=sys.stderr)
    print(file=sys.stderr)

    merged_preds, merged_agg = merge_chunks(panels, args.search_root)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "preds.json").write_text(
        json.dumps(merged_preds, indent=2, sort_keys=True)
    )
    (args.output / "aggregate.json").write_text(
        json.dumps(merged_agg, indent=2, sort_keys=True)
    )
    summary_text = write_summary(merged_agg, args.output / "summary.txt")

    print(file=sys.stderr)
    print(summary_text)
    print(f"\nWrote:", file=sys.stderr)
    print(f"  {args.output}/preds.json     ({len(merged_preds)} predictions)", file=sys.stderr)
    print(f"  {args.output}/aggregate.json", file=sys.stderr)
    print(f"  {args.output}/summary.txt", file=sys.stderr)

    if args.verify:
        maybe_reverify(merged_preds, args.output, args.dataset)


if __name__ == "__main__":
    main()
