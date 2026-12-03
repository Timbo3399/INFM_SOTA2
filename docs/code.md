# Der Code

Der Code trainiert GPT-2 auf dem Text von *The Lord of the Rings*, auf dem Cluster auch mit mehreren GPUs, und schreibt für jeden Lauf eine JSON-Datei mit allen Einstellungen und Ergebnissen. Er liegt in `src/infm_sota2/`, ein Modul pro Schritt.

## Module

In der Reihenfolge, in der ein Lauf sie braucht:

| Modul | Wofür |
|---|---|
| `__main__.py` | der Einstieg `python -m infm_sota2 <befehl>` |
| `config.py` | liest eine TOML-Datei aus `configs/` und prüft jeden Schlüssel |
| `env.py` | Arbeitsordner, Gerät, Rang unter `torchrun`, W&B-Modus und die Prozessgruppe für DDP |
| `data.py` | bereinigt den Buchtext oder lädt einen Textdatensatz vom Hugging Face Hub, teilt ihn in Training, Validierung und Test und baut Token-Fenster und Loader, dazu das Mini-Buch für Smoke-Läufe |
| `instruct.py` | liest SmolTalk (`messages` als JSONL oder Parquet), maskiert den Prompt und padet Antworten dynamisch für Instruction-Tuning |
| `model.py` | `GPTModel` mit eigenen Bausteinen, `GPTModelV2` aus den Bausteinen von PyTorch, die GPT-2-Konfigurationen und die OpenAI-Gewichte |
| `loop.py` | die Trainingsschleife `train`, dazu `evaluate` und die Checkpoints |
| `report.py` | Test-Loss, Perplexity, erzeugte Texte und wie viel davon wörtlich aus dem Trainingstext stammt |
| `train.py` | ein ganzer Lauf: `fit` setzt DDP, `torch.compile`, AdamW und W&B auf, `run` führt alles bis zur JSON-Datei zusammen |
| `results.py` | schreibt und liest die JSON-Dateien und rechnet die Tabellen für Suche und Skalierung |
| `check.py` | Job 1: prüft Rechner, GPU, Treiber, NCCL und Datenordner |
| `benchmark.py` | misst Tokens/s, Speicher und MFU, das ist Lauf Nr. 1 |

## Ein Lauf

`python -m infm_sota2 train --config configs/<lauf>.toml` geht so vor:

1. `config.load_config` liest die TOML-Datei. Fehlt ein Schlüssel oder ist einer unbekannt, bricht der Lauf mit dem Namen des Schlüssels ab.
2. `env.Environment.detect` liest Rang und Zahl der Prozesse aus den Variablen von `torchrun`. Ab zwei Prozessen startet `env.init_distributed` die Prozessgruppe.
3. `data.TextSplits.from_book` bereinigt den Buchtext aus dem Datenordner und teilt ihn.
4. `model.build_model` baut das Modell mit festem Seed. Ist `evaluate_pretrained` gesetzt, misst `report.ModelReport` vorher GPT-2 mit den OpenAI-Gewichten.
5. `train.fit` trainiert mit `loop.train`. Ist `save_checkpoint` gesetzt, lädt es danach den Stand mit dem besten Validierungs-Loss zurück.
6. `report.ModelReport` misst den Test-Loss und erzeugt die Texte.
7. `results.write_result` schreibt alles nach `results/week06/<benutzer>/<gruppe>/<lauf>-job<id>.json`.

Unter `torchrun` trainieren alle Prozesse mit. Nur Rang 0 loggt nach W&B, schreibt den Checkpoint, misst danach und schreibt die JSON-Datei. Scheitert ein Lauf an NaN im Loss oder an zu wenig GPU-Speicher, steht der Fehler in der JSON-Datei, und der Lauf bricht trotzdem mit dem Fehler ab.

## Datensätze vom Hugging Face Hub

Statt des Buchs kann ein Lauf jeden Textdatensatz vom Hub nehmen, der eine Spalte mit Text hat. In der TOML-Datei ersetzt die Tabelle `[data.huggingface]` die vier Buchschlüssel `file`, `start_line`, `end_line` und `book_title`, alles andere bleibt gleich. Ein Beispiel ist `configs/tinystories-small.toml`:

```toml
[data]
train_ratio = 0.9
val_ratio = 0.05
seq_len = 256

[data.huggingface]
path = "roneneldan/TinyStories"  # Name auf dem Hub
split = "train[:100000]"         # Split, auch als Ausschnitt
text_column = "text"             # Spalte mit dem Text
# name = "..."                   # optional: Unterkonfiguration, etwa bei wikitext
```

`TextSplits.from_huggingface` lädt den Datensatz mit `datasets.load_dataset`, mischt die Dokumente mit `seed`, teilt sie nach `train_ratio` und `val_ratio` und hängt sie je Teil mit `<|endoftext|>` aneinander, wie beim Pre-Training von GPT-2. Danach ist alles wie beim Buch: dieselben Token-Fenster, derselbe Loader, dieselbe JSON-Datei. Mit `split` lässt sich die Größe begrenzen, weil jeder Rang den ganzen Teil in den Speicher lädt und tokenisiert.

`datasets` ist keine feste Abhängigkeit, wie PyArrow beim Instruction-Tuning:

```bash
uv run --with datasets python -m infm_sota2 train --config configs/tinystories-small.toml
```

Auf dem Cluster gehört es zusätzlich in die `.venv`, und der Datensatz wird einmal auf dem Login-Knoten in den Cache geladen, damit die Rechenknoten kein Internet brauchen:

```bash
uv pip install --python .venv/bin/python datasets  # nach jedem uv sync erneut
.venv/bin/python -c "import datasets; datasets.load_dataset('roneneldan/TinyStories', split='train[:100000]')"
HF_HUB_OFFLINE=1 sbatch --nodes=2 slurm/train.sbatch --config configs/tinystories-small.toml
```

`HF_HUB_OFFLINE=1` lässt `load_dataset` nur aus dem Cache lesen. Liegt der Cache nicht unter `~/.cache/huggingface`, zeigt `HF_HOME` beim Laden und beim Abschicken auf denselben Ordner.

## GPU-Auslastung

Was der Code tut, damit die GPUs auf dem Cluster möglichst wenig warten:

- **bf16-Gradienten zwischen den GPUs:** Ab zwei GPUs und mit `precision = "bf16-mixed"` tauscht DDP die Gradienten als bf16 statt fp32 aus (`train.compress_gradients`). Das halbiert die Daten pro Schritt über InfiniBand. fp32-Läufe bleiben genau.
- **Gradient Accumulation:** `grad_accum_steps` unter `[train]` (optional, Default 1) teilt jeden Schritt in Mikro-Batches. `batch_size` bleibt die Gesamt-Batchgröße, pro GPU und Mikro-Batch sind es `batch_size / (GPUs · grad_accum_steps)` Fenster. DDP tauscht die Gradienten nur nach dem letzten Mikro-Batch aus (`no_sync`). So gehen große Batches auch dann, wenn sie nicht in den GPU-Speicher passen, und es gibt weniger Austausch zwischen den Knoten.
- **Kein GPU-Sync pro Schritt:** Die Schleife summiert den Loss auf der GPU und holt ihn nur beim Loggen, bei der Prüfung und sonst alle 50 Schritte (`loop.NAN_CHECK_EVERY`). Dazwischen kann die CPU schon die nächsten Schritte anstoßen. NaN im Loss bricht deshalb nicht sofort ab, sondern spätestens dort, und immer vor dem nächsten Checkpoint.
- **Loader:** Der Train-Loader liefert auf der GPU gepinnten Speicher, die Kopie auf die GPU läuft asynchron (`non_blocking`). Beim Buch braucht er keine Worker-Prozesse, weil ein Fenster nur ein Ausschnitt aus einem fertigen Tensor ist. Beim Instruction-Tuning padet `collate_instruct` in Python, dort arbeiten zwei Worker (`instruct.LOADER_WORKERS`).
- **Wenige Batchlängen beim Instruction-Tuning:** `collate_instruct` padet nicht auf die längste Antwort im Batch, sondern auf die nächste von acht Stufen bis `seq_len` (`instruct.pad_lengths`, bei 256 also 32, 64, …, 256). `torch.compile` läuft mit `dynamic=False` und kompiliert jede Stufe einmal statisch, statt auf langsamere Kernels für beliebige Längen auszuweichen.
- **Validierung verteilt:** Jeder Rang prüft nur seinen Teil der Validierungsfenster (`loop.shard_loader`), ein `all_reduce` summiert Loss und Tokens. Die Validierung rechnet in der Präzision des Trainings, bei bf16 also mit autocast. Test-Loss und Report nach dem Training bleiben bei fp32 auf Rang 0, damit sie mit GPT-2 original vergleichbar sind.

## Befehle

| Befehl | Wofür |
|---|---|
| `python -m infm_sota2 check [--no-internet]` | Job 1, Teil 1: Umgebung prüfen |
| `python -m infm_sota2 benchmark [--smoke]` | Job 1, Teil 2: Benchmark, Lauf Nr. 1 |
| `python -m infm_sota2 train --config <datei> [--grid-index N]` | ein Trainingslauf, `--grid-index` wählt in der Suche eine Kombination |
| `python -m infm_sota2 mini-book <ordner>` | schreibt das Mini-Buch für den Smoke-Lauf |

Lokal stellt man `uv run` davor. Auf dem Cluster laufen die Befehle über die Jobskripte, etwa `sbatch slurm/train.sbatch --config configs/smoke.toml`. Welche Jobs es gibt, steht in [dachs.md](dachs.md), welche Läufe es gibt und warum, in [cluster-training.md](cluster-training.md).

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

`--data` ist relativ zu `data/` oder absolut. Ohne `--data` gilt `data.file` aus der Konfiguration.

Statt heruntergeladener Dateien geht auch der Hub direkt, mit `--hub` oder mit `[data.huggingface]` in der TOML (dann ist `text_column` die Spalte mit den Nachrichten, bei SmolTalk `messages`):

```bash
uv run --with datasets python scripts/train_instruct.py \
  --config configs/smoltalk-small.toml --hub HuggingFaceTB/smoltalk --hub-name all --limit 50000
```

`--hub` nimmt den Split `train` und die Spalte `messages`. Hat der Datensatz einen Split `test`, bleibt er der Testteil, wie die `test-*`-Shards. `--limit` gilt je Split. `--data` und `--mini` gehen vor `[data.huggingface]`. Auf dem Cluster gilt dasselbe wie beim Pre-Training: `datasets` in die `.venv`, einmal auf dem Login-Knoten in den Cache laden, mit `HF_HUB_OFFLINE=1` abschicken (siehe [Datensätze vom Hugging Face Hub](#datensätze-vom-hugging-face-hub)). Nur Antworten und ihre EOS-Tokens tragen zum Loss bei, Prompt und Padding sind `-100`.

## Etwas ändern

- **Ein neuer Lauf** ist eine neue TOML-Datei in `configs/`. Am einfachsten kopiert man eine ähnliche und ändert die Werte. Jede Einstellung steht in der Datei; nur optionale Schlüssel wie `start_from_pretrained` haben einen Default.
- **Eine neue Einstellung** braucht ein Feld in der passenden Datenklasse in `config.py`, einen Eintrag in der Schlüsseltabelle darunter, den Schlüssel in jeder Datei in `configs/` und einen Test in `tests/test_config.py`.
- **Tests** liegen in `tests/test_<modul>.py`. `tests/helpers.py` hat ein winziges Modell, das Mini-Buch und eine Umgebung auf der CPU.
- **Vor dem Commit** laufen die Checks aus der [README](../README.md#checks). Nach Änderungen an `config.py`, `results.py` oder `train.py` gehört das Notebook im Smoke-Test dazu:
  ```bash
  uv run --with nbclient python scripts/smoke_notebook.py notebooks/workbook_timo_cluster.ipynb ausgabe.txt
  ```

Was nicht mehr gebraucht wird, auch alter Code, liegt in [old/](../old/README.md). Nichts davon wird importiert.
