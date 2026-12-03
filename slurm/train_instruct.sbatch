#!/bin/bash
#SBATCH --job-name=sota2-instruct
#SBATCH --partition=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

# Instruction-Tuning mit SmolTalk. Abschicken aus dem eigenen Klon:
#   sbatch slurm/train_instruct.sbatch
#   sbatch slurm/train_instruct.sbatch --limit 100000
#   HF_HUB_OFFLINE=1 sbatch slurm/train_instruct.sbatch --hub HuggingFaceTB/smoltalk --hub-name all
# Ohne --config gilt configs/smoltalk-small.toml mit den ersten 50000 Beispielen.
# Volle Menge: --config configs/smoltalk-small.toml ohne --limit, dann mehr --time.
# Alles hinter dem Skript geht an scripts/train_instruct.py.
set -euo pipefail

if [[ ! -f "$SLURM_SUBMIT_DIR/pyproject.toml" ]]; then
  echo "$SLURM_SUBMIT_DIR ist kein Klon des Repos. Bitte im eigenen Klon abschicken: cd <Klon> && sbatch slurm/train_instruct.sbatch" >&2
  exit 1
fi
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh

# Ohne --config den SmolTalk-Lauf nehmen, damit ein nacktes sbatch genügt.
has_config=0
has_limit=0
for arg in "$@"; do
  case "$arg" in
    --config | --config=*) has_config=1 ;;
    --limit | --limit=*) has_limit=1 ;;
  esac
done
if ((!has_config)); then
  # 50000 Beispiele passen in die Zeit oben; die volle Menge übergibt --limit selbst.
  set -- --config configs/smoltalk-small.toml "$@"
  if ((!has_limit)); then
    set -- --limit 50000 "$@"
  fi
fi

# Vor torchrun prüfen: fehlende Daten, PyArrow oder datasets sollen sofort mit
# dem passenden Befehl für den Login-Knoten abbrechen, nicht erst nach dem Start.
if ! python scripts/train_instruct.py --check "$@"; then
  cat >&2 <<'EOF'
Prüfung fehlgeschlagen. Auf dem Login-Knoten im eigenen Klon:
  uv pip install --python .venv/bin/python pyarrow  # nach jedem uv sync erneut
  uvx --from huggingface_hub hf download HuggingFaceTB/smoltalk --repo-type dataset --include "data/all/*" --local-dir data/smoltalk

Mit --hub statt der beiden Zeilen oben datasets installieren und den Datensatz
einmal in den Cache laden, siehe docs/instruct-quickstart.md.

Für den Warmstart zusätzlich data/gpt2-small-124M.pth laden, siehe docs/instruct-quickstart.md.
Danach erneut abschicken: sbatch slurm/train_instruct.sbatch
EOF
  exit 1
fi

srun --kill-on-bad-exit=1 torchrun \
  --nnodes="$SLURM_NNODES" \
  --nproc-per-node="$SLURM_GPUS_ON_NODE" \
  --rdzv-id="$SLURM_JOB_ID" \
  --rdzv-backend=c10d \
  --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
  scripts/train_instruct.py "$@"
