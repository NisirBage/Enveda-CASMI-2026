# Sourced by every casmi26 job on Rachel. Same software as the steganography project (EXP02):
# /apps/anaconda3 env "deeplearning" + the existing venv ~/envs/exp02 (torch 2.4.1+cu121, Python 3.11, NVIDIA L40 - from its job logs).
# casmi26 needs only numpy + torch on the cluster; nothing is installed.
export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1
CASMI_HOME="${CASMI_HOME:-$HOME/casmi26}"
PAYLOAD="${PAYLOAD:-$CASMI_HOME/hpc_payload_fp}"
CASMI_VENV="${CASMI_VENV:-$HOME/envs/exp02}"
source /apps/anaconda3/bin/activate deeplearning
[ -f "$CASMI_VENV/bin/activate" ] && source "$CASMI_VENV/bin/activate"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/casmi_mpl" XDG_CACHE_HOME="${TMPDIR:-/tmp}/casmi_cache"
cd "$PAYLOAD/code"
echo "== $(date) $(hostname) job ${PBS_JOBID:-none}"
python -c "import sys, numpy, torch; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
