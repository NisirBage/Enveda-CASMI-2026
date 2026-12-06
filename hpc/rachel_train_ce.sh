#!/bin/bash
# casmi26 on Rachel - one contrastive-embedding training run (exp29); resubmits itself (up to 6 times) when it stops cleanly before the walltime.
#   qsub -v CFG=hpc/configs/<name>.json hpc/rachel_train_ce.sh        (from $HOME/casmi26/hpc_payload_fp/code)
#PBS -N c26_ce
#PBS -q gpu
#PBS -l select=1:ncpus=4:ngpus=0:mem=16gb
#PBS -l place=scatter:shared
#PBS -l walltime=06:00:00
#PBS -j oe
source "$HOME/casmi26/hpc_payload_fp/code/hpc/rachel_env.sh"
NAME=$(python -c "import json;print(json.load(open('$CFG'))['name'])")
OUT="$CASMI_HOME/runs/$NAME"; mkdir -p "$OUT"
if [ -n "$SMOKE" ]; then OUT="$OUT/smoke"; mkdir -p "$OUT"; python hpc/train_contrastive_torch.py --config "$CFG" --payload "$PAYLOAD" --out "$OUT" --workers 3 --limit-batches "$SMOKE"; exit $?; fi
python hpc/train_contrastive_torch.py --config "$CFG" --payload "$PAYLOAD" --out "$OUT" --max-runtime-hours 5.5 --workers 3
rc=$?
echo "== exit $rc"
if [ $rc -eq 75 ]; then
  n=$(ls "$OUT"/resubmit_* 2>/dev/null | wc -l)
  if [ "$n" -lt 6 ]; then touch "$OUT/resubmit_$((n+1))"; qsub -v CFG="$CFG" "$PAYLOAD/code/hpc/rachel_train_ce.sh"; echo "resubmitted"; fi
fi
exit $rc
