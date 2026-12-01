# Instruction-Tuning mit SmolTalk

Diese Anleitung beschreibt den kompletten Weg von einem frischen Klon bis zu einem
instruction-getunten GPT-2 Small auf dem Cluster, inklusive W&B, Auswertung und
den Stolperfallen, die wir schon hatten. Sie ergänzt [code.md](code.md) und
[dachs.md](dachs.md); dort stehen die allgemeinen Befehle und die Slurm-Umgebung.

Wer nur schnell starten will, liest [instruct-quickstart.md](instruct-quickstart.md).

## Kurzfassung

```bash
# auf dem Login-Knoten im eigenen Klon
bash slurm/setup.sh
uv pip install --python .venv/bin/python pyarrow

# Training auf 150k Beispielen, benannter Lauf
sbatch --time=04:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml \
  --limit 150000 --name smoltalk-small-pretrained-150k
```

Ergebnis: `results/week06/$USER/week6-instruct/…-job<ID>.json`, Checkpoint unter
`checkpoints/`, Kurven im W&B-Projekt `hochschule-offenburg/SOTA_2`.

## 1. Was trainiert wird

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
- **Volles Fine-Tuning:** alle Gewichte werden trainiert, kein LoRA, kein
  Einfrieren.

`configs/smoltalk-small.toml` startet dagegen mit Zufallsgewichten. Sie ist für
den schnellen Pipeline-Test gedacht, nicht für ein sinnvolles Instruct-Modell.

## 2. Stand und bisherige Läufe

| Lauf | Daten | Dauer | Status | Bemerkung |
|---|---|---|---|---|
| Mini-Smoke (CPU) | Mini-SmolTalk, keine echten Daten | Sekunden | ok | prüft nur den Ablauf |
| 1k Warmstart-Smoke | 1.000 | Minuten | ok | Loss startet deutlich unter Zufallsstart |
| 50k Fine-Tuning | 50.000 | rund 15 min auf einer L40S | ok | `eval_every = 2000`, deshalb nur 2 W&B-Punkte |
| 100k / 150k | 100.000 / 150.000 | rund 30 / 45 min | offen | `log_every = 250` ist eingebaut |

Das Run-Protokoll am Ende der Datei bitte nach jedem Lauf ergänzen. Ohne
Protokoll geht verloren, welche Zahl zu welchem Lauf gehört.

## 3. Einmal auf dem Login-Knoten einrichten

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

`data/`, `checkpoints/`, `logs/` und `wandb/` stehen in `.gitignore` und bleiben
lokal. Nur die JSON-Dateien unter `results/` werden eingecheckt.

## 4. Daten und Aufteilung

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
- Die volle SmolTalk-Menge sind rund 500.000 Gespräche.

Beim Start druckt das Skript die tatsächlichen Größen, zum Beispiel für 50k und
die Pretrained-Config (`train_ratio = 0.9`, `val_ratio = 0.01`):

```text
Daten: /home/.../data/smoltalk/data/all (train 49451, val 549, test 50000)
```

`val_ratio` zählt relativ zum Trainingspool; die Validierung bekommt also rund
1,1 % der Trainingsgespräche, nicht 0,01 %.

**Wichtig für die Reproduzierbarkeit:** `--limit` landet nicht in der JSON-Datei.
Deshalb den Lauf über `--name` beschriften, etwa
`--name smoltalk-small-pretrained-150k`, und die Zeile im Run-Protokoll ergänzen.
Nur so ist später klar, auf wie vielen Beispielen die Zahl beruht.

## 5. Vorabprüfung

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
Der Check trainiert nicht.

## 6. Läufe

Alle Befehle werden im Klon abgeschickt, sonst findet Slurm die Logs nicht.
`--time` überschreibt die Voreinstellung im Skript (3 Stunden).

### Ohne externe Daten

```bash
sbatch --time=00:10:00 slurm/train_instruct.sbatch \
  --mini --config configs/smoke-cpu.toml
```

`--mini` schreibt `data/mini-smoltalk.jsonl` im SmolTalk-Schema und schaltet W&B
ab. Der Lauf braucht weder SmolTalk noch PyArrow.

### Kleiner echter SmolTalk-Lauf, Zufallsstart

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

### Echte Fine-Tuning-Läufe

```bash
# 50k, rund 15 min
sbatch --time=01:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml \
  --limit 50000 --name smoltalk-small-pretrained-50k

# 100k, rund 30 min
sbatch --time=02:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml \
  --limit 100000 --name smoltalk-small-pretrained-100k

# 150k, rund 45 min
sbatch --time=04:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml \
  --limit 150000 --name smoltalk-small-pretrained-150k

# volle Menge, mehrere Stunden einplanen
sbatch --time=12:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml \
  --name smoltalk-small-pretrained-full
```

**Checkpoint überschreiben:** Der Checkpoint heißt
`checkpoints/<name>-gpus1.pth`. Ohne `--name` überschreibt jeder neue Lauf den
alten. Wer den 50k-Stand behalten will, gibt dem längeren Lauf einen neuen Namen,
wie oben. Die JSON-Dateien sind wegen der Job-ID ohnehin eindeutig.

## 7. W&B und Monitoring

Projekt: `hochschule-offenburg/SOTA_2`, Run-Name `<name>-gpus1-<benutzer>`.
Ohne Internet auf dem Rechenknoten `WANDB_MODE=offline` setzen. Auf den Knoten,
auf denen wir bisher trainiert haben, erreicht W&B das Internet; dort funktioniert
`WANDB_MODE=online` oder gar keine Variable. Nach einem Offline-Lauf auf dem
Login-Knoten synchronisieren:

```bash
uv run wandb sync wandb/offline-run-*
```

Was wann geloggt wird:

| Metrik | Wann |
|---|---|
| `train/loss` | alle `train.log_every` Schritte (in der Pretrained-Config 250) |
| `val/loss` | alle `train.eval_every` Schritte und am Ende jeder Epoche |
| `epoch`, `tokens_seen` | mit jedem Punkt |
| `throughput/tokens_per_second` | mit jedem Punkt, über alle Prozesse |

`train/loss` ist das Mittel seit dem letzten Log-Punkt, nicht seit Trainingsbeginn.
`log_every = 0` bedeutet: nur bei der Prüfung loggen. Genau daher hatte der erste
50k-Lauf nur zwei Punkte (Schritt 2000 und Schluss bei rund 2.900): `eval_every`
war 2000 und es gab noch kein `log_every`. Das ist kein Fehler, es wurde nur
nichts dazwischen geloggt. Die Kurve lässt sich nachträglich nicht rekonstruieren.

Im Slurm-Log steht nur der Anfang (Datengrößen) und das Ende (`Ergebnis: …`), nicht
jeder Schritt. Live verfolgen:

```bash
squeue -u "$USER"
tail -f "$(ls -t logs/sota2-instruct-*.out | head -n 1)"
```

## 8. Ergebnisse lesen

Nach dem Job:

```bash
sacct -j <Job-ID> --format=JobID,State,ExitCode,Elapsed,MaxRSS
ls -t results/week06/$USER/week6-instruct/*.json | head
```

Erwartete Dateien:

```text
results/week06/<benutzer>/week6-instruct/<name>-gpus1-job<ID>.json
checkpoints/<name>-gpus1.pth
```

Die JSON-Datei enthält unter anderem:

- `error`: `null` bei Erfolg, sonst die Fehlermeldung.
- `config`: die vollständigen Einstellungen inklusive `train.log_every`.
- `environment.git_commit`: der Commit, aus dem der Lauf kam.
- `result`: `steps`, `tokens_seen`, `best_val_loss`, `best_step`, `val_losses`.
- `test_loss` und `perplexity`: auf dem Testteil.
- `texts`: generierte Beispiele des fertigen Modells.
- `pretrained`: GPT-2 **vor** dem Fine-Tuning (`test_loss`, `perplexity`,
  `texts`, `copied`) – nur mit `evaluate_pretrained = true`.
- `fit_seconds`, `peak_memory_gb`, `mfu`.

Kurz auswerten:

```bash
latest=$(ls -t results/week06/$USER/week6-instruct/*.json | head -n 1)
.venv/bin/python - "$latest" <<'PY'
import json
import sys

record = json.load(open(sys.argv[1]))
print("label:", record["label"])
print("error:", record["error"])
print("test_loss:", record["test_loss"], "perplexity:", record["perplexity"])
if record["pretrained"]:
    print("pretrained test_loss:", record["pretrained"]["test_loss"])
result = record["result"]
if result:
    print("steps:", result["steps"], "tokens:", result["tokens_seen"])
    print("best_val_loss:", result["best_val_loss"], "bei", result["best_step"])
    print("val_losses:", result["val_losses"])
PY
```

Ein Lauf ist erfolgreich, wenn:

- `sacct` den Zustand `COMPLETED` und `ExitCode 0:0` zeigt,
- im Log `Ergebnis: ...` steht und kein Traceback auftaucht,
- in der JSON-Datei `error` `null` ist,
- `test_loss` und `perplexity` endlich sind.

Für den Vergleich „vorher/nachher“ die `test_loss` aus `pretrained` und aus dem
obersten Feld gegenüberstellen. `texts` zeigt, ob das Modell überhaupt im
Antwortformat bleibt; nach 50k Beispielen ist es noch schwach.

**Vor dem Lauf committen.** `environment.git_commit` ist der HEAD des Repos;
uncommittete Änderungen erscheinen nicht in der JSON-Datei.

## 9. Einstellungen ändern

Alles steht in der TOML-Datei. Die wichtigsten Schalter:

| Schlüssel | Bedeutung |
|---|---|
| `start_from_pretrained` | `true`: GPT-2-Gewichte laden statt Zufallsstart |
| `model.context_length` | Muss für den Warmstart `1024` sein |
| `data.seq_len` | Trainingslänge, höchstens `model.context_length` |
| `data.train_ratio` / `data.val_ratio` | Aufteilung des Trainingspools |
| `data.val_ratio` | Größer = aussagekräftigere Validierung, aber langsamere Prüfung |
| `train.batch_size` | Gesamtbatch über alle Prozesse |
| `train.learning_rate` | Beim Fine-Tuning kleiner als beim Zufallsstart |
| `train.epochs` | Mehr Epochen, wenn der Loss noch fällt |
| `train.eval_every` | Größer stellen, wenn die Validierung zu lange dauert |
| `train.log_every` | Zug-Loss alle N Schritte loggen, `0` heißt nur bei der Prüfung |
| `train.precision` | Auf der L40S `bf16-mixed` |
| `train.compile_backend` | `inductor` für den echten Lauf, `none` zum Debuggen |

CLI-Overrides gehen an `scripts/train_instruct.py`:

| Option | Wirkung |
|---|---|
| `--config` | andere TOML-Datei |
| `--data` | andere Datenquelle, relativ zu `data/` oder absolut |
| `--limit` | höchstens N Beispiele je Quelle |
| `--seq-len` | kürzere Fenster, praktisch für Smokes |
| `--train-ratio`, `--val-ratio` | Aufteilung überschreiben |
| `--name` | Laufname, Ergebnis- und Checkpoint-Name |
| `--group` | Ergebnisordner und W&B-Gruppe |
| `--check` | nur Daten, PyArrow und Gewichte prüfen |

Beispiel:

```bash
sbatch --time=02:00:00 slurm/train_instruct.sbatch \
  --config configs/smoltalk-small-pretrained.toml \
  --limit 20000 --seq-len 256 --val-ratio 0.02
```

Mehr Daten oder mehr Epochen? Zuerst mehr **verschiedene** Daten, solange der
Validierungs-Loss noch fällt. Erst danach `epochs = 2`; dann sieht das Modell
dieselben Gespräche erneut.

## 10. Von null reproduzieren

1. Klon auf dem Login-Knoten aktualisieren und `bash slurm/setup.sh` ausführen.
2. `uv pip install --python .venv/bin/python pyarrow` ausführen.
3. SmolTalk mit dem `hf download`-Befehl nach `data/smoltalk` laden.
4. GPT-2-Gewichte nach `data/gpt2-small-124M.pth` laden.
5. `--check` mit `configs/smoltalk-small-pretrained.toml` ausführen.
6. Mini-Smoke und 1k-Warmstart-Smoke abschicken.
7. Den gewünschten Lauf mit `--limit` und `--name` abschicken.
8. JSON und Checkpoint einsammeln, Zahlen ins Run-Protokoll eintragen.
9. Nur die JSON-Datei committen, nicht `data/`, `checkpoints/` oder `wandb/`.

## 11. Code-Landkarte

Für alle, die später etwas ändern müssen:

| Datei | Aufgabe |
|---|---|
| `scripts/train_instruct.py` | CLI, `--limit`/`--name`, `--check`, Aufruf von `train.run` |
| `src/infm_sota2/instruct.py` | SmolTalk lesen (JSONL/Parquet), Rollen maskieren, Splits, Mini-Daten |
| `src/infm_sota2/train.py` | ein ganzer Lauf: DDP, W&B, Warmstart, JSON, Checkpoint |
| `src/infm_sota2/loop.py` | Trainingsschleife, `eval_every`, `log_every`, Evaluierung |
| `src/infm_sota2/config.py` | TOML-Schema; `start_from_pretrained` und `log_every` sind optional |
| `src/infm_sota2/model.py` | GPT-2-Download samt SHA-256, `load_pretrained`, Format-Umwandlung |
| `configs/smoltalk-small-pretrained.toml` | Fine-Tuning ab GPT-2, `log_every = 250` |
| `configs/smoltalk-small.toml` | gleicher Ablauf, aber Zufallsstart |
| `slurm/train_instruct.sbatch` | Jobskript, Voreinstellungen, Abbruch mit Hinweisen |
| `tests/test_instruct.py` | Reader, Maskierung, Splits, `--check`-Quelle |
| `tests/test_train.py` | Warmstart, Kontextprüfung, JSON, Fehlerfälle |
| `tests/test_loop.py` | `log_every`, `eval_every`, Checkpoints |
| `tests/test_config.py` | optionale Schlüssel und Typen |

Die wichtigsten Commits zu diesem Ablauf:

- `ff01b67` – Instruction-Dataloader, Skript, Config, Slurm-Job.
- `13512a8` – Warmstart ab GPT-2, Pretrained-Config, diese Anleitung.
- `9b5e346` – `log_every` für den Zug-Loss zwischen den Prüfungen.

## 12. Betriebswissen und typische Fehler

| Meldung / Problem | Ursache | Abhilfe |
|---|---|---|
| `Parquet input requires PyArrow` | PyArrow fehlt in `.venv` | `uv pip install --python .venv/bin/python pyarrow` |
| Nach `uv run` ist PyArrow wieder weg | uv synchronisiert die Umgebung | auf dem Cluster `.venv/bin/python` statt `uv run` |
| `data/smoltalk/data/all is not a file or directory` | SmolTalk fehlt | `hf download`-Befehl aus Abschnitt 3 |
| `data/gpt2-small-124M.pth not found` | GPT-2-Gewichte fehlen | Download-Befehl aus Abschnitt 3 |
| `start_from_pretrained needs model.context_length 1024` | falscher Kontext in der TOML | `context_length = 1024` setzen |
| `CUDA out of memory` | Batch oder `seq_len` zu groß | `--seq-len 256` oder kleinere `batch_size` |
| `DUE TO TIME LIMIT` | Lauf zu lang | `--time` erhöhen oder `--limit` senken |
| W&B bricht ohne API-Key ab | kein Login auf dem Knoten | `WANDB_MODE=offline`, danach `wandb sync` |
| Nur zwei Punkte im W&B-Dashboard | `log_every` fehlt bzw. alt | `log_every = 250` in der TOML; alter Lauf bleibt spärlich |
| Checkpoint vom alten Lauf überschrieben | gleicher `--name` | neuen `--name` verwenden |
| Job endet sofort ohne Log | aus einem anderen Ordner abgeschickt | im Klon `sbatch` aufrufen |
| `setup.sh` findet Python nicht | uv-Umgebung auf dem Knoten kaputt | siehe unten |

Wenn die uv-Umgebung auf dem Knoten kaputt ist, half bisher:

```bash
uv python install 3.13
uv sync --no-dev --locked --python 3.13 --managed-python
bash slurm/setup.sh
uv pip install --python .venv/bin/python pyarrow
```

Weitere Notizen:

- `slurm/setup.sh` legt die `.venv` an, füllt den tiktoken-Cache und schreibt
  `data/mini-book.txt`.
- Läuft ein Job nicht, zuerst `logs/sota2-instruct-<ID>.out` und
  `sacct -j <ID>` ansehen; dort steht der eigentliche Fehler.
- Bei mehreren GPUs gilt `batch_size` über alle Prozesse; er muss durch die Zahl
  der GPUs teilbar sein.
- `--time` im `sbatch`-Aufruf überschreibt die Voreinstellung im Skript.

## 13. Grenzen und nächste Schritte

Das ist echtes Full Fine-Tuning, kein LoRA und kein Instruction-Tuning eines
bereits instruct-getunten Modells. GPT-2 Small ist klein und SmolTalk ist breit;
ein guter Assistent wird daraus nicht.

Sinnvolle Reihenfolge für bessere Ergebnisse:

1. 150k Beispiele statt 50k (rund 45 min).
2. Bei weiter fallendem Validierungs-Loss: volle Menge oder `epochs = 2`.
3. Lernrate vorsichtig anpassen; `5e-5` ist ein üblicher Startwert.
4. Erst danach ein größeres Modell oder ein Modell mit Instruction-Pretraining
   (z. B. SmolLM2-Instruct); das braucht andere Modell- und Tokenizer-Anbindung.

## 14. Run-Protokoll

Bitte nach jedem Lauf eine Zeile ergänzen. Die JSON-Datei ist die Quelle, das
Protokoll die schnelle Übersicht.

| Datum | Name | Daten | Dauer | val_loss | test_loss | W&B | Bemerkung |
|---|---|---|---|---|---|---|---|
| – | 1k Warmstart-Smoke | 1.000 | Minuten | – | – | – | Pipeline ok |
| – | smoltalk-small-pretrained | 50.000 | ca. 15 min | – | – | 2 Punkte | vor `log_every` |
|  |  |  |  |  |  |  |  |
