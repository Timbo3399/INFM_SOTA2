#!/bin/bash
#SBATCH --job-name=sota2-pretrain
#SBATCH --partition=gpu_h100
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=96
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=FAIL

# sbatch --nodes=2 --mail-user="$SOTA2_MAIL" slurm/pretrain.sbatch --config configs/hauptlauf.toml
set -euo pipefail

if [[ ! -f "$SLURM_SUBMIT_DIR/pyproject.toml" ]]; then
  echo "$SLURM_SUBMIT_DIR ist kein Klon des Repos. Bitte im eigenen Klon abschicken: cd <Klon> && sbatch slurm/pretrain.sbatch" >&2
  exit 1
fi
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh

run_dir=$(python -m infm_sota2 pretrain --print-run-dir "$@")
# Mit einer Zeile im Log, damit man sieht, dass dieser Job nichts gerechnet hat
if [[ -f "$run_dir/DONE" ]]; then
  echo "Fertig (Budget erreicht): $run_dir/DONE liegt schon da, nichts zu tun."
  exit 0
fi
if [[ -f "$run_dir/STOP" ]]; then
  echo "Angehalten (STOP): $run_dir/STOP liegt da, kein Schritt in diesem Job."
  exit 0
fi
end=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
limit=$(squeue -h -j "$SLURM_JOB_ID" -o %l)
end_epoch=$(date -d "$end" +%s)
stop_at=$((end_epoch - ${SOTA2_STOP_MINUTES:-20} * 60))

# Bei Fehler bricht set -e vor dem Abschicken des Nachfolgers ab.
srun --kill-on-bad-exit=1 torchrun \
  --nnodes="$SLURM_NNODES" \
  --nproc-per-node="$SLURM_GPUS_ON_NODE" \
  --rdzv-id="$SLURM_JOB_ID" \
  --rdzv-backend=c10d \
  --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
  -m infm_sota2 pretrain --resume auto --stop-at "$stop_at" "$@"

if [[ -f "$run_dir/STOP" || -f "$run_dir/DONE" ]]; then
  exit 0
fi
n=${SOTA2_CHAIN_JOB:-1}
if ((n >= 5)); then
  echo "Nach fünf Jobs endet die Kette. Bitte den Stand prüfen und neu abschicken."
  exit 0
fi
extra=()
if [[ -n "${SLURM_MEM_PER_NODE:-}" ]]; then
  extra+=(--mem="${SLURM_MEM_PER_NODE}M")
fi
if [[ -n "${SOTA2_MAIL:-}" ]]; then
  extra+=(--mail-user="$SOTA2_MAIL")
fi
SOTA2_CHAIN_JOB=$((n + 1)) sbatch --dependency=afterany:"$SLURM_JOB_ID" \
  --partition="$SLURM_JOB_PARTITION" --nodes="$SLURM_NNODES" \
  --gres=gpu:"$SLURM_GPUS_ON_NODE" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
  --time="$limit" "${extra[@]}" "$SLURM_SUBMIT_DIR/slurm/pretrain.sbatch" "$@"
