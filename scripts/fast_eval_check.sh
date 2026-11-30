#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N pm_fast_check
#$ -l h_rt=4:00:00
#$ -l tmem=32G
#$ -l h_vmem=32G
#$ -l h=!hoots*
# Check of the two evaluator changes of 2026-11-28 on a real checkpoint, on a
# CPU node (no GPU needed, so it does not wait behind the GPU queue):
#   1. streaming evaluation with parallel lanes (genuine_eval --stream-lanes)
#      against the one-lane walk, on the first CHUNKS chunks of the test day,
#      same device, same code;
#   2. the whole test day with LANES lanes against the prediction json that
#      the one-lane evaluator wrote on a GPU for the same checkpoint;
#   3. several rollout seeds in one batch (stylized_facts --rollout-seeds) at
#      a fixed kappa, small rollouts: one result folder per seed.
# Writes everything to OUT and prints a comparison.  It reads the checkpoint
# of SRC and never writes there.
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/physics_mimic_fast}"
DATA="${DATA:-/SAN/medic/TFOW/data/events_book/cbse_btcusdt_7d_book_20261008}"
CACHE="${CACHE:-/SAN/medic/TFOW/data/events_book/cbse_btcusdt_45d_book/.day_cache}"
SRC="${SRC:-/SAN/medic/TFOW/reviewer_data/experiments/physics_mimic_zmax_btc7d/z6/intf-full-s1}"
OUT="${OUT:-/SAN/medic/TFOW/reviewer_data/experiments/physics_mimic_fast_check/cpu}"
TAG="${TAG:-intf-full-s1}"
LANES="${LANES:-32}"
CHUNKS="${CHUNKS:-192}"
MAXFILES="${MAXFILES:-7}"
cd "$REPO" || exit 1
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
source "$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p "$OUT"
hostname; date; cat "$REPO/DEPLOYED_FROM"
CK="$OUT/best_model.pt"
cp "$SRC/train/best_model.pt" "$CK" || exit 1
KAPPA="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['rate_scale_k'])" "$SRC/sf_r1/stylized_facts_${TAG}.json" 2>/dev/null)"
[ -n "$KAPPA" ] || KAPPA=1.0

gen(){   # gen <name> <extra flags...>
  local name="$1"; shift
  local t0; t0=$(date +%s)
  python3 -u -m volume_set_mtpp.evaluation.genuine_eval --checkpoint "$CK" --data-dir "$DATA" --max-files "$MAXFILES" --cache-dir "$CACHE" \
    --seq-length 1024 --stride 1024 --batch-size 64 --device cpu --label "$TAG" \
    --streaming --dt-horizon 60 --dt-grid-min 1e-5 --dt-grid-points 64 --output "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
  echo "GEN $name rc=$? seconds=$(( $(date +%s) - t0 ))"
  grep "^STREAMING" "$OUT/$name.log"
}
gen short_one   --stream-max-chunks "$CHUNKS"
gen short_lanes --stream-max-chunks "$CHUNKS" --stream-lanes "$LANES"
gen full_lanes  --stream-lanes "$LANES"

python3 - "$OUT" "$SRC/genuine_${TAG}.json" <<'PY'
import json, os, sys
out, ref = sys.argv[1], sys.argv[2]
keys = ["n_genuine_events", "overall_nll_per_event", "time_nll_per_event", "mark_nll_per_event",
        "time_rescaling_ks", "compensator_mean_u", "compensator_var_u", "time_mae_seconds",
        "time_mae_log", "genuine_mark_accuracy", "genuine_mark_perplexity"]
def load(p):
    try:
        return json.load(open(p))
    except Exception as e:
        print("cannot read", p, e); return None
def compare(title, a, b):
    print(f"\n{title}")
    if a is None or b is None:
        print("  MISSING"); return
    worst = 0.0
    for k in keys:
        x, y = a.get(k), b.get(k)
        rel = abs(x - y) / max(abs(x), abs(y), 1e-30)
        worst = max(worst, rel)
        print(f"  {k:<26} {x!r:>24} {y!r:>24}  rel diff {rel:.2e}")
    print(f"  LARGEST_REL_DIFF {worst:.2e}   lanes {a.get('stream_lanes')} vs {b.get('stream_lanes', 'one per zone (old code)')}")
compare("first chunks, CPU: one lane (left) vs parallel lanes (right)",
        load(os.path.join(out, "short_one.json")), load(os.path.join(out, "short_lanes.json")))
compare("whole test day: parallel lanes on CPU (left) vs the one-lane result written on a GPU (right)",
        load(os.path.join(out, "full_lanes.json")), load(ref))
PY

t0=$(date +%s)
python3 -u -m volume_set_mtpp.evaluation.stylized_facts --data-dir "$DATA" --max-files "$MAXFILES" --cache-dir "$CACHE" \
  --checkpoint "$CK" --label "$TAG" --device cpu --sampler thinning-exact --calibrate-sampler thinning-exact \
  --warm-windows 16 --burn-in 60 --context-mode carried --match-durations --fixed-k "$KAPPA" \
  --seq-length 1024 --stride 1024 --batch-size 256 --rollout-duration 120 --rollout-sequences 8 \
  --bucket-seconds 1.0 --max-real-windows 4096 --output-dir "$OUT/sf_r{seed}" --rollout-seeds 1,2,3 > "$OUT/sf_batch.log" 2>&1
echo; echo "SF_BATCH rc=$? seconds=$(( $(date +%s) - t0 )) kappa=$KAPPA"
grep -E "ROLLOUT_BATCH|ROLLOUT_SEED|THINNING_EXACT|SIM events|WARM_START|FIXED_K" "$OUT/sf_batch.log" | cut -c1-420
python3 - "$OUT" "$TAG" <<'PY'
import json, os, sys
out, tag = sys.argv[1], sys.argv[2]
for r in (1, 2, 3):
    p = os.path.join(out, f"sf_r{r}", f"stylized_facts_{tag}.json")
    try:
        j = json.load(open(p))
    except Exception as e:
        print("MISSING", p, e); continue
    th = j["thinning_stats"]
    print(f"seed {r}: rollout_seed={j['rollout_seed']} batch={j['rollout_batch']} k={j['rate_scale_k']:.4f} "
          f"rate={j['headline']['F0 mean event rate (ev/s)']['model']:.2f} n_seq={th['n_seq']} arrivals={th['arrivals']} "
          f"batch_n_seq={th.get('batch_n_seq')} fano={[round(x, 1) for x in j['facts_model']['f5_fano_vs_scale']]}")
PY
date
