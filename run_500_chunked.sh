#!/usr/bin/env bash
#
# Run the full 500-instance SWE-bench Verified set in chunks, then stitch
# the per-chunk eval reports into a single aggregate. Resumable — Ctrl-C
# and re-launch picks up where it left off (chunks with a saved aggregate
# report are skipped).
#
# Pre-flight: ./serve_vllm.sh running in another terminal (vLLM on :6068).
#
# Usage:
#   ./run_500_chunked.sh                          # default yaml
#   ./run_500_chunked.sh qwen3.6-thinking.yaml    # explicit yaml
#
# Env knobs:
#   CHUNK_SIZE=50      instances per chunk
#   TOTAL=500          dataset size (default = full Verified)
#   STITCH=1           run stitch_chunks.py at the end
#   WORKERS=8          parallel workers per chunk (passed to run_panel.sh)
#
# Disk note: each chunk's sweb.eval.* images are kept on disk so successive
# chunks can reuse shared base layers (most images in a repo share ~80% of
# their layers). Peak disk for the full 500 set is ~140 GB on the host's
# /var/lib/docker (layer dedup), not 500×3 GB nominal as `docker images`
# might suggest.

set -euo pipefail
cd "$(dirname "$0")"

YAML="${1:-qwen3.6-thinking.yaml}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
TOTAL="${TOTAL:-500}"
STITCH="${STITCH:-1}"

if [[ ! -f "$YAML" ]]; then
    echo "ERROR: yaml not found: $YAML" >&2
    exit 2
fi

# Compute chunk slices: 0:50, 50:100, ..., 450:500
CHUNKS=()
i=0
while [[ $i -lt $TOTAL ]]; do
    end=$((i + CHUNK_SIZE))
    [[ $end -gt $TOTAL ]] && end=$TOTAL
    CHUNKS+=("$i:$end")
    i=$end
done

YAML_TAG="$(basename "$YAML" .yaml)"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_TAG="full_${TOTAL}_${YAML_TAG}_${STAMP}"
STITCH_OUT="$RUN_TAG"

echo "================================================================"
echo "[chunked] FULL Verified-${TOTAL} run via ${#CHUNKS[@]} chunks of ${CHUNK_SIZE}"
echo "================================================================"
echo "[chunked] yaml:        $YAML"
echo "[chunked] chunks:      ${CHUNKS[*]}"
echo "[chunked] stitch:      $([[ $STITCH == 1 ]] && echo "ON (combine to $STITCH_OUT/ at end)" || echo "OFF")"
echo "[chunked] expected wall time: ~$(( ${#CHUNKS[@]} * 3 ))h on workers=8 (rough)"
echo

panel_dirs=()
chunk_idx=0
total_chunks=${#CHUNKS[@]}

for slice in "${CHUNKS[@]}"; do
    chunk_idx=$(( chunk_idx + 1 ))

    # Resumability: check whether this slice's panel already finished
    # (aggregate report exists). Skip if so.
    # The `|| true` traps the case where the glob has no matches — `ls`
    # exits 2, pipefail propagates that to the pipe, and set -e would
    # otherwise kill the whole script silently.
    slice_safe=$(echo "$slice" | tr ':' '_')
    existing_report=$(ls -1t hosted_vllm__*panel-${CHUNK_SIZE}-*slice_${slice_safe}-*.json 2>/dev/null | head -1 || true)
    existing_panel=$(ls -1dt runs/panel_${CHUNK_SIZE}_*slice_${slice_safe}_*/ 2>/dev/null | head -1 || true)

    echo
    echo "----------------------------------------------------------------"
    echo "[chunked] chunk $chunk_idx/$total_chunks  slice=$slice  $(date '+%Y-%m-%d %H:%M:%S')"
    echo "----------------------------------------------------------------"

    if [[ -n "$existing_report" && -n "$existing_panel" ]]; then
        echo "[chunked]   ✓ already completed (report: $(basename "$existing_report"))"
        echo "[chunked]   skipping; will be included in stitching"
        panel_dirs+=("$existing_panel")
    else
        SLICE="$slice" ./run_panel.sh "$CHUNK_SIZE" "$YAML"

        # Capture the panel dir produced this chunk (same pipefail trap)
        latest_panel=$(ls -1dt runs/panel_${CHUNK_SIZE}_*slice_${slice_safe}_*/ 2>/dev/null | head -1 || true)
        if [[ -z "$latest_panel" ]]; then
            echo "[chunked]   WARNING: no panel dir found for slice $slice — stitching may skip it" >&2
        else
            panel_dirs+=("$latest_panel")
        fi
    fi
done

echo
echo "================================================================"
echo "[chunked] ALL CHUNKS DONE  $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

if [[ $STITCH == 1 ]]; then
    if [[ ${#panel_dirs[@]} -eq 0 ]]; then
        echo "[chunked]   no panel dirs collected — skipping stitch" >&2
        exit 1
    fi
    echo "[chunked] stitching ${#panel_dirs[@]} chunk(s) → $STITCH_OUT/"
    python3 stitch_chunks.py "${panel_dirs[@]}" -o "$STITCH_OUT"
    echo
    echo "[chunked] FINAL SUMMARY ($STITCH_OUT/summary.txt):"
    echo
    cat "$STITCH_OUT/summary.txt"
fi
