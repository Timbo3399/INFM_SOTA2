# Instruction-Tuning: Kurzanleitung

Der kurze Weg von der Einrichtung bis zum Lauf auf DACHS. Die allgemeinen
Cluster-Befehle stehen in [dachs.md](dachs.md), der Aufbau des Codes in
[code.md](code.md).

## 1. Einmal auf dem Login-Knoten einrichten

Im eigenen Klon:

```bash
bash slurm/setup.sh
uv pip install --python .venv/bin/python pyarrow

uvx --from huggingface_hub hf download HuggingFaceTB/smoltalk \
  --repo-type dataset --include "data/all/*" --local-dir data/smoltalk

.venv/bin/python -c "from pathlib import Path; from infm_sota2.model import GPT2_SMALL_WEIGHTS_SHA256, GPT2_SMALL_WEIGHTS_URL, download_weights; download_weights(GPT2_SMALL_WEIGHTS_URL, GPT2_SMALL_WEIGHTS_SHA256, Path('data/gpt2-small-124M.pth'))"
```

Nach jedem `uv sync` oder `slurm/setup.sh` PyArrow erneut installieren. Die
GPT-2-Gewichte braucht nur der Warmstart; der Zufallsstart kommt ohne sie aus.

Statt `hf download` und PyArrow geht es auch direkt über den Hub mit dem Paket
`datasets`. Es lädt SmolTalk einmal in den Cache (`~/.cache/huggingface`), danach
lesen die Jobs nur noch von dort:

```bash
uv pip install --python .venv/bin/python datasets
.venv/bin/python -c "import datasets; datasets.load_dataset('HuggingFaceTB/smoltalk', 'all', split='train'); datasets.load_dataset('HuggingFaceTB/smoltalk', 'all', split='test')"
```

Im Job dann `--hub HuggingFaceTB/smoltalk --hub-name all` anhängen und mit
`HF_HUB_OFFLINE=1` abschicken, etwa
`HF_HUB_OFFLINE=1 sbatch slurm/train_instruct.sbatch --hub HuggingFaceTB/smoltalk --hub-name all`.

## 2. Prüfen

```bash
.venv/bin/python scripts/train_instruct.py --check \
  --config configs/smoltalk-small-pretrained.toml
```

Der Check prüft Pfad, Shards, PyArrow und beim Warmstart die GPT-2-Gewichte,
trainiert aber nicht. Fehlt etwas, bricht auch der Slurm-Job vor `torchrun` ab.

## 3. Trainieren

Kurzer Pipeline-Test ohne echte Daten (schreibt `data/mini-smoltalk.jsonl`, ohne
W&B):

```bash
sbatch --time=00:10:00 slurm/train_instruct.sbatch \
  --mini --config configs/smoke-cpu.toml
```

Zufallsstart auf 1.000 echten Beispielen:

```bash
sbatch --time=00:20:00 slurm/train_instruct.sbatch --limit 1000
```

Warmstart ab GPT-2 mit 50k oder 150k Beispielen:

```bash
sbatch --time=01:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml \
  --limit 50000 --name smoltalk-small-pretrained-50k

sbatch --time=04:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml \
  --limit 150000 --name smoltalk-small-pretrained-150k
```

Ohne `--config` gilt `configs/smoltalk-small.toml` (Zufallsstart) mit 50k.
`--limit` gilt je Quelle (`train-*` und `test-*`), die volle Menge sind rund
500k Gespräche. Ohne `--name` überschreibt jeder Lauf denselben Checkpoint.
`--time` überschreibt die Voreinstellung im Jobskript. Weitere Optionen sind
`--seq-len`, `--train-ratio`, `--val-ratio`, `--data`, `--hub`, `--hub-name` und
`--group`.

## 4. Was trainiert wird

Nur Assistant-Antworten und ihr EOS-Token zählen zum Loss; Rollen-Marker,
Prompts und Padding sind `-100`. Der Warmstart nutzt `context_length = 1024`,
damit die GPT-2-Positionsgewichte exakt laden; trainiert wird mit
`seq_len = 512`. Das ist Full Fine-Tuning, kein LoRA.

## 5. Ergebnisse

```text
results/week06/$USER/week6-instruct/<name>-gpus1-job<ID>.json
checkpoints/<name>-gpus1.pth
```

W&B: Projekt `hochschule-offenburg/SOTA_2`. `train/loss` erscheint alle 250
Schritte (`train.log_every`), `val/loss` alle 2000 (`train.eval_every`). Ohne
Internet auf dem Rechenknoten `WANDB_MODE=offline` setzen und später mit
`uv run wandb sync wandb/offline-run-*` synchronisieren. Im Slurm-Log steht der
Anfang (Datengrößen) und das Ende (`Ergebnis: ...`); live mit
`tail -f "$(ls -t logs/sota2-instruct-*.out | head -n 1)"`.

Ein Lauf ist erfolgreich, wenn `sacct` `COMPLETED`/`0:0` zeigt, im Log kein
Traceback steht und in der JSON-Datei `error` `null` sowie `test_loss` und
`perplexity` endlich sind. `pretrained` enthält den Vergleich vor dem
Fine-Tuning, `texts` die generierten Beispiele.

## 6. Typische Fehler

| Meldung | Abhilfe |
|---|---|
| `Parquet input requires PyArrow` | `uv pip install --python .venv/bin/python pyarrow` |
| Nach `uv run` ist PyArrow wieder weg | auf dem Cluster `.venv/bin/python` statt `uv run` |
| `... is not a file or directory` | SmolTalk mit dem `hf download`-Befehl laden |
| `data/gpt2-small-124M.pth not found` | GPT-2-Gewichte laden (Schritt 1) |
| `start_from_pretrained needs model.context_length 1024` | `context_length = 1024` in der TOML |
| `CUDA out of memory` | `--seq-len 256` oder kleinere `batch_size` |
| `DUE TO TIME LIMIT` | `--time` erhöhen oder `--limit` senken |
| Nur zwei Punkte im W&B-Dashboard | `train.log_every = 250` setzen |
| Job endet sofort ohne Log | im Klon abschicken, nicht aus einem anderen Ordner |

Die vollständigen Einstellungen stehen in `configs/smoltalk-small*.toml`.
