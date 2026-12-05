#!/bin/bash
# casmi26 on Rachel - acceptance: payload integrity, numpy == exp23, GPU == numpy, then a 300-batch timing run. Writes nothing final.
#   qsub hpc/rachel_acceptance.sh        (from $HOME/casmi26/hpc_payload_fp/code)
#PBS -N c26_accept
#PBS -q gpu
#PBS -l select=1:ncpus=4:ngpus=0:mem=16gb
#PBS -l place=scatter:shared
#PBS -l walltime=01:00:00
#PBS -j oe
source "$HOME/casmi26/hpc_payload_fp/code/hpc/rachel_env.sh"
python hpc/acceptance.py --payload "$PAYLOAD" || { echo "ACCEPTANCE FAILED - no training"; exit 1; }
python hpc/train_fp_torch.py --config hpc/configs/fp_exp22arch.json --payload "$PAYLOAD" --out "$CASMI_HOME/runs/_smoke" \
       --limit-batches 300
