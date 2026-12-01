# Instruction-Tuning mit SmolTalk

Diese Anleitung beschreibt den kompletten Weg von einem frischen Klon bis zu einem
instruction-getunten GPT-2 Small auf dem Cluster. Sie ergänzt [code.md](code.md)
und [dachs.md](dachs.md); dort stehen die allgemeinen Befehle und die Slurm-Umgebung.

## Was trainiert wird

- **Modell:** GPT-2 Small als `GPTModelV2`: 12 Layer, 12 Heads, 768 Embedding,
  Vokabular 50.257. Mit dem getrennten `out_head` dieses Repos sind es rund
  162 Mio. Parameter.
- **Start:** `configs/smoltalk-small-pretrained.toml` lädt die GPT-2-Gewichte aus
  `data/gpt2-small-124M.pth`. Die Datei ist das Format von `GPTModel`;
  `load_pretrained` wandelt sie für `GPTModelV2` um.
- **Daten:** `HuggingFaceTB/smoltalk` mit der Spalte `messages`.
- **Loss:** Nur Antworten und ihre EOS-Tokens zählen. System-, User- und
  Assistant-Marker, Prompt-Tokens und Padding sind `-100`.
- **Kontext:** Das Modell hat 1024 Positionen, damit die GPT-2-Positionsgewichte
  exakt laden. Trainiert wird mit `seq_len = 512`; längere Gespräche werden
  abgeschnitten.

`configs/smoltalk-small.toml` startet dagegen mit Zufallsgewichten. Sie ist für
den schnellen Pipeline-Test gedacht, nicht für ein sinnvolles Instruct-Modell.

## 1. Einmal auf dem Login-Knoten einrichten

Im eigenen Klon auf DACHS:

```bash
cd ~/INFM_SOTA2
bash slurm/setup.sh
```

Danach PyArrow in die vorhandene `.venv` installieren:

```bash
uv pip install --python .venv/bin/python pyarrow
```

> `uv sync` und `slurm/setup.sh` entfernen PyArrow wieder, weil es nicht in
> `pyproject.toml` steht. Nach jedem Sync den Befehl erneut ausführen.

SmolTalk laden:

```bash
uvx --from huggingface_hub hf download HuggingFaceTB/smoltalk \
  --repo-type dataset --include "data/all/*" --local-dir data/smoltalk
```

GPT-2-Gewichte laden. Bewusst mit `.venv/bin/python` statt `uv run`, damit uv
nicht erneut synchronisiert und PyArrow entfernt:

```bash
.venv/bin/python -c "from pathlib import Path; from infm_sota2.model import GPT2_SMALL_WEIGHTS_SHA256, GPT2_SMALL_WEIGHTS_URL, download_weights; download_weights(GPT2_SMALL_WEIGHTS_URL, GPT2_SMALL_WEIGHTS_SHA256, Path('data/gpt2-small-124M.pth'))"
```

Kontrolle:

```bash
ls -lh data/smoltalk/data/all/train-*.parquet \
       data/smoltalk/data/all/test-*.parquet \
       data/gpt2-small-124M.pth
```

## 2. Daten und Vorabprüfung

Erwartete Ablage:

```text
data/smoltalk/data/all/train-*.parquet
data/smoltalk/data/all/test-*.parquet
```

`InstructSplits.from_path` liest genau diese Dateien direkt im Ordner:

- `train-*` bildet den Trainingspool. Daraus entstehen Training und Validierung.
- `test-*` bleibt der Testteil.
- Gibt es keine `test-*`-Dateien, entstehen alle drei Teile aus dem Trainingspool.
- `--limit N` gilt **je Quelle**: höchstens N Gespräche aus `train-*` und
  höchstens N aus `test-*`. Gelesen wird in sortierter Dateireihenfolge.

Vor dem Abschicken prüfen:

```bash
.venv/bin/python scripts/train_instruct.py --check \
  --config configs/smoltalk-small-pretrained.toml
```

Die Ausgabe sieht so aus:

```text
ok: /home/of/of_of/<kürzel>/INFM_SOTA2/data/smoltalk/data/all (N train, M test)
```

Der Check prüft Pfad, Shards, PyArrow und beim Warmstart zusätzlich
`data/gpt2-small-124M.pth`. Fehlt etwas, bricht der Slurm-Job vor `torchrun` ab.

## 3. Smoke-Läufe

### Ohne externe Daten

```bash
sbatch --time=00:10:00 slurm/train_instruct.sbatch \
  --mini --config configs/smoke-cpu.toml
```

`--mini` schreibt `data/mini-smoltalk.jsonl` im SmolTalk-Schema und schaltet W&B
ab. Der Lauf braucht weder SmolTalk noch PyArrow.

### Kleiner echter SmolTalk-Lauf

```bash
sbatch --time=00:20:00 slurm/train_instruct.sbatch --limit 1000
```

Das nutzt `configs/smoltalk-small.toml`, also Zufallsstart. Er prüft den
Parquet-Pfad, die Maskierung und die JSON-Datei.

### Kleiner Warmstart-Lauf

```bash
sbatch --time=00:20:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml \
  --limit 1000 --seq-len 256 --val-ratio 0.05
```

`--seq-len 256` hält den Smoke schnell, `--val-ratio 0.05` gibt genug
Validierungsbeispiele für eine sinnvolle Zahl. Im Log sollte der Loss deutlich
niedriger starten als beim Zufallsstart; nach 1.000 Beispielen sind die Texte
trotzdem noch schwach.

## 4. Der erste echte Lauf

```bash
WANDB_MODE=offline sbatch --time=04:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml --limit 50000
```

`WANDB_MODE=offline` verhindert, dass der Job an fehlendem Internet auf den
Rechenknoten scheitert. Die Ergebnisse liegen trotzdem unter `results/`.
Wer W&B online will, lässt die Variable weg oder nutzt `WANDB_MODE=online`.

Die volle SmolTalk-Menge läuft ohne `--limit`, braucht aber mehr Zeit:

```bash
WANDB_MODE=offline sbatch --time=12:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml
```

## 5. Beobachten und prüfen

```bash
squeue -u "$USER"
tail -f "$(ls -t logs/sota2-instruct-*.out | head -n 1)"
```

Nach dem Job:

```bash
sacct -j <Job-ID> --format=JobID,State,ExitCode,Elapsed,MaxRSS
ls -t results/week06/$USER/week6-instruct/*.json | head
```

Erwartete Dateien:

```text
results/week06/<benutzer>/week6-instruct/smoltalk-small-pretrained-gpus1-job<ID>.json
checkpoints/smoltalk-small-pretrained-gpus1.pth
```

Ein Lauf ist erfolgreich, wenn:

- `sacct` den Zustand `COMPLETED` und `ExitCode 0:0` zeigt,
- im Log `Ergebnis: ...` steht und kein Traceback auftaucht,
- in der JSON-Datei `error` `null` ist,
- `test_loss` und `perplexity` endlich sind.

Im W&B-Dashboard erscheint `train/loss` mit `log_every = 250` alle 250 Schritte,
`val/loss` weiterhin nur bei jeder Prüfung (`eval_every`). Ohne `log_every` gibt es
nur die Punkte der Prüfungen.

Mit `evaluate_pretrained = true` enthält die JSON-Datei zusätzlich den Schlüssel
`pretrained` mit Test-Loss und Texten von GPT-2 **vor** dem Fine-Tuning. So lässt
sich der Unterschied direkt vergleichen.

## 6. Einstellungen ändern

Alles steht in der TOML-Datei. Die wichtigsten Schalter:

| Schlüssel | Bedeutung |
|---|---|
| `start_from_pretrained` | `true`: GPT-2-Gewichte laden statt Zufallsstart |
| `model.context_length` | Muss für den Warmstart `1024` sein |
| `data.seq_len` | Trainingslänge, höchstens `model.context_length` |
| `data.train_ratio` / `data.val_ratio` | Aufteilung des Trainingspools |
| `train.batch_size` | Gesamtbatch über alle Prozesse |
| `train.learning_rate` | Beim Fine-Tuning kleiner als beim Zufallsstart |
| `train.epochs` | Mehr Epochen, wenn der Loss noch fällt |
| `train.eval_every` | Größer stellen, wenn die Validierung zu lange dauert |
| `train.log_every` | Zug-Loss alle N Schritte loggen, `0` heißt nur bei der Prüfung |
| `train.precision` | Auf der L40S `bf16-mixed` |
| `train.compile_backend` | `inductor` für den echten Lauf, `none` zum Debuggen |

CLI-Overrides gehen an `scripts/train_instruct.py`, zum Beispiel:

```bash
sbatch --time=02:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml \
  --limit 20000 --seq-len 256 --val-ratio 0.02
```

## 7. Von null reproduzieren

1. Klon auf dem Login-Knoten aktualisieren und `bash slurm/setup.sh` ausführen.
2. `uv pip install --python .venv/bin/python pyarrow` ausführen.
3. SmolTalk mit dem `hf download`-Befehl nach `data/smoltalk` laden.
4. GPT-2-Gewichte nach `data/gpt2-small-124M.pth` laden.
5. `--check` mit `configs/smoltalk-small-pretrained.toml` ausführen.
6. Mini-Smoke und 1k-Warmstart-Smoke abschicken.
7. Den 50k-Lauf abschicken.
8. JSON und Checkpoint einsammeln, Ergebnisse committen.

## 8. Typische Fehler

| Meldung | Ursache | Abhilfe |
|---|---|---|
| `Parquet input requires PyArrow` | PyArrow fehlt in `.venv` | `uv pip install --python .venv/bin/python pyarrow` |
| `data/smoltalk/data/all is not a file or directory` | SmolTalk fehlt | `hf download`-Befehl aus Schritt 1 |
| `data/gpt2-small-124M.pth not found` | GPT-2-Gewichte fehlen | Download-Befehl aus Schritt 1 |
| `start_from_pretrained needs model.context_length 1024` | falscher Kontext in der TOML | `context_length = 1024` setzen |
| `CUDA out of memory` | Batch oder `seq_len` zu groß | `--seq-len 256` oder kleinere `batch_size` |
| `DUE TO TIME LIMIT` | Lauf zu lang | `--time` erhöhen oder `--limit` senken |
| W&B bricht ohne API-Key ab | kein Login auf dem Cluster | `WANDB_MODE=offline` oder `WANDB_MODE=disabled` |
| Job endet sofort ohne Log | aus einem anderen Ordner abgeschickt | im Klon `sbatch` aufrufen |

## 9. Grenzen

Das ist echtes Full Fine-Tuning, kein LoRA und kein Instruction-Tuning eines
bereits instruct-getunten Modells. GPT-2 Small ist klein und SmolTalk ist breit;
ein guter Assistent wird daraus nicht. Für bessere Ergebnisse zuerst mehr
Beispiele und eine zweite Epoche probieren, danach ein größeres Modell oder ein
Modell mit Instruction-Pretraining.
