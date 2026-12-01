# Instruction-Tuning: Kurzanleitung

Die Kurzfassung zum Loslegen. Alles Weitere steht in
[instruct-tuning.md](instruct-tuning.md) (kompletter Ablauf) und
[dachs.md](dachs.md) (Cluster, Slurm, Umgebung).

## 1. Einmal auf dem Login-Knoten einrichten

Im eigenen Klon:

```bash
bash slurm/setup.sh
uv pip install --python .venv/bin/python pyarrow

uvx --from huggingface_hub hf download HuggingFaceTB/smoltalk \
  --repo-type dataset --include "data/all/*" --local-dir data/smoltalk

.venv/bin/python -c "from pathlib import Path; from infm_sota2.model import GPT2_SMALL_WEIGHTS_SHA256, GPT2_SMALL_WEIGHTS_URL, download_weights; download_weights(GPT2_SMALL_WEIGHTS_URL, GPT2_SMALL_WEIGHTS_SHA256, Path('data/gpt2-small-124M.pth'))"
```

Nach jedem `uv sync` oder `slurm/setup.sh` PyArrow erneut installieren.

## 2. Prüfen

```bash
.venv/bin/python scripts/train_instruct.py --check \
  --config configs/smoltalk-small-pretrained.toml
```

## 3. Trainieren

```bash
sbatch --time=04:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml \
  --limit 150000 --name smoltalk-small-pretrained-150k
```

Rund 45 Minuten. Ohne `--name` wird der Checkpoint des vorigen Laufs
überschrieben. Ohne Internet auf dem Rechenknoten `WANDB_MODE=offline` davor.

## 4. Ergebnisse

```text
results/week06/$USER/week6-instruct/<name>-gpus1-job<ID>.json
checkpoints/<name>-gpus1.pth
```

W&B: Projekt `hochschule-offenburg/SOTA_2`. `train/loss` erscheint alle 250
Schritte, `val/loss` alle 2000. In der JSON-Datei müssen `error` `null` und
`test_loss` endlich sein.

## 5. Wenn etwas fehlt

Fehlermeldungen, Smokes, W&B, alle Einstellungen und die Auswertung stehen in
[instruct-tuning.md](instruct-tuning.md).
