#!/usr/bin/env bash
#
# Run a panel of N SWE-bench Verified instances, evaluate them with the
# official harness, and print the final pass rate.
#
# Three phases:
#   1. agent run    — mini-extra swebench --slice 0:N → preds.json
#   2. evaluation   — swebench.harness.run_evaluation → per-instance reports
#   3. score        — parse the aggregate report and print resolved / total
#
# Usage:
#   ./run_panel.sh                                                       # 20 instances, default yaml
#   ./run_panel.sh 50                                                    # 50 instances
#   ./run_panel.sh 20 qwen3.6-thinking.yaml # explicit yaml
#
# Env:
#   WORKERS   parallelism for both phases (default 8, paired with vLLM's
#             --max-num-seqs 8 — each worker has one in-flight request, so
#             this saturates the batcher).
#   SUBSET    dataset to run against. Default: 'verified' (the bundled
#             princeton-nlp/SWE-bench_Verified split).


set -euo pipefail
cd "$(dirname "$0")"

N="${1:-20}"
OVERRIDES_FILE="${2:-qwen3.6-thinking.yaml}"
WORKERS="${WORKERS:-8}"
SUBSET="${SUBSET:-verified}"
# SLICE controls which range of the dataset to run. Default = first N rows.
# Override with e.g. SLICE=50:100 to run the chunked-500 setup.
if [[ -v SLICE ]]; then
    SLICE_OVERRIDDEN=1
else
    SLICE_OVERRIDDEN=0
fi
SLICE="${SLICE:-0:$N}"

if [[ ! -f "$OVERRIDES_FILE" ]]; then
    echo "[run_panel] overrides file not found: $OVERRIDES_FILE" >&2
    exit 2
fi

[[ -f .env ]] && set -a && source .env && set +a
: "${VLLM_API_KEY:?VLLM_API_KEY not set — copy .env.example to .env and fill in}"

# Agent container up
if [[ -z "$(docker compose ps -q agent 2>/dev/null)" ]]; then
    echo "[run_panel] container not running — bringing it up (one-time build on first launch)..." >&2
    docker compose up -d --build
fi

# vLLM endpoint reachable
if ! curl -s -m 3 "http://localhost:6068/v1/models" \
        -H "Authorization: Bearer $VLLM_API_KEY" >/dev/null; then
    echo "[run_panel] ERROR: vLLM not reachable at localhost:6068" >&2
    echo "[run_panel]   start vLLM in another terminal:  ./serve_vllm.sh" >&2
    exit 1
fi

TAG="$(basename "$OVERRIDES_FILE" .yaml)"
STAMP="$(date +%Y%m%d_%H%M%S)"
# When SUBSET is a path (not just "verified"), include its basename in the
# output dir name so different perturbation conditions don't collide.
SUBSET_TAG=""
if [[ "$SUBSET" != "verified" ]]; then
    SUBSET_TAG="_$(basename "$SUBSET" .parquet)"
fi
# If SLICE was set in env (chunked runner), tag the dir name with the slice
# so chunked runs don't collide and resume can find prior chunk dirs.
SLICE_TAG=""
if [[ "$SLICE_OVERRIDDEN" == 1 ]]; then
    SLICE_TAG="_slice_$(echo "$SLICE" | tr ':' '_')"
fi
PANEL_DIR="runs/panel_${N}_${TAG}${SUBSET_TAG}${SLICE_TAG}_${STAMP}"
RUN_ID="panel-${N}-${TAG}${SUBSET_TAG}${SLICE_TAG}-${STAMP}"

mkdir -p "$PANEL_DIR"

echo "[run_panel] N:           $N"
echo "[run_panel] overrides:   $OVERRIDES_FILE"
echo "[run_panel] subset:      $SUBSET"
echo "[run_panel] slice:       $SLICE"
echo "[run_panel] workers:     $WORKERS"
echo "[run_panel] output dir:  $PANEL_DIR/"
echo "[run_panel] eval run_id: $RUN_ID"
echo

# ---------------------------------------------------------------------------
# Phase 1: agent runs predictions
# ---------------------------------------------------------------------------
echo "[run_panel] === Phase 1: agent run (mini-extra swebench --slice 0:$N) ==="
docker compose exec -T \
    -e VLLM_API_KEY \
    -e OPENAI_API_KEY="$VLLM_API_KEY" \
    -e HOSTED_VLLM_API_KEY="$VLLM_API_KEY" \
    -e MSWEA_CONFIGURED=1 \
    -e MSWEA_COST_TRACKING=ignore_errors \
    agent bash -c "
set -e
cd /work
mini-extra swebench \
    --subset $SUBSET --split test \
    --slice $SLICE \
    -c swebench_backticks.yaml \
    -c /work/$OVERRIDES_FILE \
    --workers $WORKERS \
    --redo-existing \
    -o /work/$PANEL_DIR
"

if [[ ! -f "$PANEL_DIR/preds.json" ]]; then
    echo "[run_panel] ERROR: no preds.json produced — agent run failed" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Phase 2: SWE-bench official eval harness
# ---------------------------------------------------------------------------
echo
echo "[run_panel] === Phase 2: SWE-bench eval harness ==="
docker compose exec -T agent bash -c "
set -e
cd /work
python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Verified \
    --predictions_path $PANEL_DIR/preds.json \
    --max_workers $WORKERS \
    --run_id $RUN_ID
"

# ---------------------------------------------------------------------------
# Phase 3: parse the aggregate report and print score
# ---------------------------------------------------------------------------
echo
echo "[run_panel] === Phase 3: results ==="

# The harness writes <model_name>.<run_id>.json at /work (== swe-bench/ on
# host via the bind mount). Find it on the host directly.
# `|| true` traps the no-match case so set -e doesn't kill us silently
# before the explicit error check below has a chance to fire.
REPORT=$(ls *"${RUN_ID}".json 2>/dev/null | head -1 || true)
if [[ -z "$REPORT" ]]; then
    echo "[run_panel] ERROR: aggregate report not found" >&2
    exit 1
fi

python3 - "$REPORT" "$PANEL_DIR" <<'PY'
import json, sys
report_path, panel_dir = sys.argv[1], sys.argv[2]
r = json.load(open(report_path))
# IMPORTANT: r['total_instances'] is the SIZE OF THE DATASET the harness
# loaded (always the full 500-row Verified set), NOT the number of
# experiments we ran. The number actually evaluated is submitted_instances.
dataset_size = r.get('total_instances', 0)
submitted = r.get('submitted_instances', 0)
completed = r.get('completed_instances', 0)
resolved = r.get('resolved_instances', 0)
unresolved = r.get('unresolved_instances', 0)
errored = len(r.get('error_ids', []))
empty = len(r.get('empty_patch_ids', []))
pct_of_sub  = 100.0 * resolved / submitted if submitted else 0.0
pct_of_done = 100.0 * resolved / completed if completed else 0.0

print()
print(f"  Dataset size (harness loaded): {dataset_size}")
print(f"  Submitted (ours):              {submitted}")
print(f"  Completed evaluation:          {completed}")
print(f"  Resolved:                      {resolved}   ({pct_of_sub:.1f}% of submitted, {pct_of_done:.1f}% of completed)")
print(f"  Unresolved:                    {unresolved}")
print(f"  Errored:                       {errored}")
print(f"  Empty patch:                   {empty}")
print()
print(f"  Aggregate report: {report_path}")
print(f"  Per-instance logs: logs/run_evaluation/<run_id>/<model>/<instance>/")
print(f"  Trajectories:      {panel_dir}/<instance>/")
print()
if r.get('resolved_ids'):
    print("  Resolved instances:")
    for i in r['resolved_ids']:
        print(f"    PASS  {i}")
if r.get('unresolved_ids'):
    print("  Unresolved instances:")
    for i in r['unresolved_ids']:
        print(f"    FAIL  {i}")
if r.get('error_ids'):
    print("  Errored instances:")
    for i in r['error_ids']:
        print(f"    ERR   {i}")
PY
