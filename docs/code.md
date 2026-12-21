# Der Code

Der Code trainiert GPT-2 auf Textdaten aus Parquet-Dateien, auf dem Cluster auch mit mehreren GPUs, und schreibt für jeden Lauf eine JSON-Datei mit allen Einstellungen und Ergebnissen. Er liegt in `src/infm_sota2/`, ein Modul pro Schritt.

## Hauptlauf mit GPTModelV3

[`tokens.py`](../src/infm_sota2/tokens.py) liest mit `prepare-tokens` die Textspalte der Parquet-Dateien, die ein oder mehrere Glob-Muster nach `--train` treffen. Jedes Dokument endet mit dem GPT-2-Endtoken. Die Dateien enthalten je zwei Byte pro Token. `TokenWindows` liest per Memory-Map vollständige Fenster samt nächstem Zieltoken innerhalb derselben Datei. Die Validierungsdaten liegen separat in `val.bin`.

[`pretrain.py`](../src/infm_sota2/pretrain.py) steuert mit `pretrain` die Zahl der Schritte, Gradient Accumulation und den Lernratenverlauf. `last.pt` enthält Gewichte, Optimizer, Datenposition, Budget und W&B-ID. `--resume auto` setzt den Lauf auch bei geänderter GPU-Zahl fort. Für das Instruct-Tuning übernimmt `scripts/train_instruct.py --init` nur die Gewichte. Die [Anleitung zum Hauptlauf](hauptlauf.md) beschreibt die Slurm-Jobs und die Dateien `STOP` und `DONE`.

## Module

In der Reihenfolge, in der ein Lauf sie braucht:

| Modul | Wofür |
|---|---|
| `__main__.py` | der Einstieg `python -m infm_sota2 <befehl>` |
| `config.py` | liest eine TOML-Datei aus `configs/` und prüft jeden Schlüssel |
| `env.py` | Arbeitsordner, Gerät, Rang unter `torchrun`, W&B-Modus und die Prozessgruppe für DDP |
| `data.py` | liest Parquet-Splits, baut Token-Fenster und Loader und schreibt die kleinen Parquet-Dateien für Smoke-Läufe |
| `instruct.py` | liest SmolTalk (`messages` als JSONL oder Parquet), maskiert den Prompt und padet Antworten dynamisch für Instruction-Tuning |
| `model.py` | `GPTModel` mit eigenen Bausteinen, `GPTModelV2` aus den Bausteinen von PyTorch, die GPT-2-Konfigurationen und die OpenAI-Gewichte |
| `loop.py` | die Trainingsschleife `train`, dazu `evaluate` und die Checkpoints |
| `report.py` | Test-Loss, Perplexity, erzeugte Texte und wie viel davon wörtlich aus dem Trainingstext stammt |
| `train.py` | ein ganzer Lauf: `fit` setzt DDP, `torch.compile`, AdamW und W&B auf, `run` führt alles bis zur JSON-Datei zusammen |
| `results.py` | schreibt und liest die JSON-Dateien und rechnet die Tabellen für Suche und Skalierung |
| `check.py` | Job 1: prüft Rechner, GPU, Treiber, NCCL und Datenordner |
| `benchmark.py` | misst Tokens/s, Speicher und MFU, das ist Lauf Nr. 1 |
| `api.py` | OpenAI-kompatible Chat-API mit Pydantic, inklusive Streaming |
| `serve.py` | lädt einen Checkpoint und startet die API mit uvicorn |

## Ein Lauf

`python -m infm_sota2 train --config configs/<lauf>.toml` geht so vor:

1. `config.load_config` liest die TOML-Datei. Fehlt ein Schlüssel oder ist einer unbekannt, bricht der Lauf mit dem Namen des Schlüssels ab.
2. `env.Environment.detect` liest Rang und Zahl der Prozesse aus den Variablen von `torchrun`. Ab zwei Prozessen startet `env.init_distributed` die Prozessgruppe.
3. `data.TextSplits.from_parquet` lädt die konfigurierten Parquet-Splits aus dem Datenordner.
4. `model.build_model` baut das Modell mit festem Seed. Ist `evaluate_pretrained` gesetzt, misst `report.ModelReport` vorher GPT-2 mit den OpenAI-Gewichten.
5. `train.fit` trainiert mit `loop.train`. Ist `save_checkpoint` gesetzt, lädt es danach den Stand mit dem besten Validierungs-Loss zurück.
6. `report.ModelReport` misst den Test-Loss und erzeugt die Texte.
7. `results.write_result` schreibt alles nach `results/week06/<benutzer>/<gruppe>/<lauf>-job<id>.json`.

Unter `torchrun` trainieren alle Prozesse mit. Nur Rang 0 loggt nach W&B, schreibt den Checkpoint, misst danach und schreibt die JSON-Datei. Scheitert ein Lauf an NaN im Loss oder an zu wenig GPU-Speicher, steht der Fehler in der JSON-Datei, und der Lauf bricht trotzdem mit dem Fehler ab.

## Befehle

| Befehl | Wofür |
|---|---|
| `python -m infm_sota2 check [--no-internet]` | Job 1, Teil 1: Umgebung prüfen |
| `python -m infm_sota2 benchmark [--smoke]` | Job 1, Teil 2: Benchmark, Lauf Nr. 1 |
| `python -m infm_sota2 train --config <datei> [--grid-index N]` | ein Trainingslauf, `--grid-index` wählt in der Suche eine Kombination |
| `python -m infm_sota2 mini-parquet <ordner>` | schreibt drei kleine Parquet-Splits für den Smoke-Lauf |
| `python -m infm_sota2 fetch-data --config <datei>` | lädt den Hugging-Face-Datensatz aus `data.dataset` einmalig nach `data/<ID>/` |
| `python -m infm_sota2 serve --config <datei> --checkpoint <datei>` | startet die Chat-API, siehe [api.md](api.md) |

Lokal stellt man `uv run` davor. Auf dem Cluster laufen die Befehle über die Jobskripte, etwa `sbatch slurm/train.sbatch --config configs/smoke-cpu.toml`. Welche Jobs es gibt, steht in [dachs.md](dachs.md), welche Läufe es gibt und warum, in [cluster-training.md](cluster-training.md).

Instruction-Tuning läuft über ein eigenes Skript, weil es die Daten selbst baut und `train.run` mit `data=...` aufruft:

```bash
# Smoke-Lauf ohne fremde Daten, schreibt data/mini-smoltalk.jsonl
uv run python scripts/train_instruct.py --config configs/smoke-cpu.toml --mini --seq-len 32

# SmolTalk als Parquet unter data/smoltalk/data/all/ (train-* und test-*)
uv run --with pyarrow python scripts/train_instruct.py \
  --config configs/smoltalk-small.toml --data smoltalk/data/all --limit 50000

# Fine-Tuning ab GPT-2 Small statt Zufallsstart
uv run --with pyarrow python scripts/train_instruct.py \
  --config configs/smoltalk-small-pretrained.toml --limit 50000
```

Einmalig laden: `uvx --from huggingface_hub hf download HuggingFaceTB/smoltalk --repo-type dataset --include "data/all/*" --local-dir data/smoltalk`. Auf dem Cluster gehört PyArrow zusätzlich in die `.venv`: `uv pip install --python .venv/bin/python pyarrow`. `uv sync` entfernt es wieder, dann den Befehl erneut ausführen.

Auf dem Cluster schickt `sbatch slurm/train_instruct.sbatch` den Lauf mit `configs/smoltalk-small.toml` und den ersten 50000 Beispielen ab. Argumente dahinter gehen an das Skript, etwa `--limit 100000`; ein eigenes `--config` ersetzt die Voreinstellung. Vor `torchrun` prüft `--check` Datenquelle, PyArrow und beim Warmstart die GPT-2-Gewichte.

`start_from_pretrained = true` in einer TOML lädt `data/gpt2-small-124M.pth` statt neuer Zufallsgewichte. Dafür muss `model.context_length` bei `1024` bleiben, weil die Positionsgewichte von GPT-2 sonst nicht exakt passen. Den Ablauf von der Einrichtung bis zum Lauf beschreibt die [Kurzanleitung](instruct-quickstart.md).

`--data` ist relativ zu `data/` oder absolut. Ohne `--data` gilt `data.instruct_files` aus der Konfiguration. Nur Antworten und ihre EOS-Tokens tragen zum Loss bei, Prompt und Padding sind `-100`.

## Etwas ändern

- **Ein neuer Lauf** ist eine neue TOML-Datei in `configs/`. Am einfachsten kopiert man eine ähnliche und ändert die Werte. Jede Einstellung steht in der Datei; nur optionale Schlüssel wie `start_from_pretrained` haben einen Default.
- **Eine neue Einstellung** braucht ein Feld in der passenden Datenklasse in `config.py`, einen Eintrag in der Schlüsseltabelle darunter, den Schlüssel in jeder Datei in `configs/` und einen Test in `tests/test_config.py`.
- **Tests** liegen in `tests/test_<modul>.py`. `tests/helpers.py` hat ein winziges Modell, die Smoke-Parquet-Daten und eine Umgebung auf der CPU.
- **Vor dem Commit** laufen die Checks aus der [README](../README.md#checks). Nach Änderungen an `config.py`, `results.py` oder `train.py` gehört das Notebook im Smoke-Test dazu:
  ```bash
  uv run --with nbclient python scripts/smoke_notebook.py notebooks/workbook_timo_cluster.ipynb ausgabe.txt
  ```

Was nicht mehr gebraucht wird, auch alter Code, liegt in [old/](../old/README.md). Nichts davon wird importiert.
