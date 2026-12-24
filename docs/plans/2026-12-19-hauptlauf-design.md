# Hauptlauf über die Ferien: Entwurf

Stand: dritte Fassung vom 19.12.2026, von der Gruppe freigegeben. Am 20.12.2026 geändert: DCLM kommt zu FineWeb-Edu dazu, das Instruct-Tuning nimmt smol-smoltalk statt SmolTalk. Am 24.12.2026 ergänzt: Verlängerung auf 80 Mrd. Tokens mit einem zweiten Durchgang, siehe [Nachtrag](#nachtrag-vom-24122026-verlängerung). Umgesetzt wird nach dem [Umsetzungsplan](2026-12-19-hauptlauf-plan.md). Ausgangsstand ist `main` bei Commit `aee6aeb`. Die Anleitung für die Gruppe steht in [docs/hauptlauf.md](../hauptlauf.md).

## Warum

Woche 10 verlangt den Hauptlauf mit eigener Architektur: Pre-Training, Instruct-Tuning, testen. Danach kommt das Modell über die Chat-API in die Arena des Prof, wo Menschen und ein großes LLM die Antworten bewerten. Seit dem 17.12. ist der Login auf DACHS und dem bwUniCluster gesperrt. Der Code muss deshalb vorher fertig und getestet sein. Wie lange wir danach rechnen können, wissen wir nicht.

## Entschieden am 19.12.

| Frage | Entscheidung |
|---|---|
| Architektur und Größe | fester Qwen3-Block, rund 1 Mrd. Parameter, eine Config |
| Ablation und Gegenprobe | keine; die Unit-Tests prüfen die Bausteine |
| Daten | FineWeb-Edu und DCLM im Verhältnis 60 zu 40 wie bei SmolLM2; nur Datensätze, die ohne Lizenz zum Akzeptieren und ohne Freischaltung laden |
| Wo | bwUniCluster, 2 Knoten mit je 4 H100; DACHS nur zum Ausweichen |
| Budget | 40 Mrd. Tokens; wird die Zeit knapp, senkt jemand das Budget. Der Abfall beginnt dann sofort, solange das neue Budget höchstens das 1,25-Fache der gesehenen Tokens ist, sonst bei 80 % des neuen Budgets |
| Ablage | ein gemeinsamer Workspace auf dem bwUniCluster |
| Sicherung | nach Pre-Training und Instruct-Tuning einmal per `scp` auf einen eigenen Rechner |
| Job-Kette | der Job schickt am Ende seinen Nachfolger ab, aber nur nach einer sauberen Pause |
| Lernrate | Warmup, dann konstant, am Ende ein linearer Abfall (WSD) |
| Wer macht was | wer zuerst kann; vor dem Starten oder Anhalten kurz in der Gruppe Bescheid sagen |
| Grundsatz | so einfach wie möglich, nur was der Lauf braucht |

## Ziele und Grenzen

Ziele:

- Ein `sbatch`-Befehl startet den Hauptlauf. Er läuft über einen oder mehrere 72-Stunden-Jobs, bis das Token-Budget erreicht ist.
- Jede Person aus der Gruppe kann den Lauf anhalten, fortsetzen und den letzten Stand laden.
- Reicht die Cluster-Zeit nicht, lässt sich der Lauf früher sauber beenden.
- Instruct-Tuning auf smol-smoltalk ab unserem eigenen Checkpoint.
- Alles ist vorher lokal auf der CPU getestet, auch Pause und Fortsetzen.

Nicht dabei:

- Ablation, Gegenprobe und Schalter im Modell.
- Kopien außerhalb des Clusters per Code, etwa auf Hugging Face oder Google Drive.
- Eine Sperre gegen zwei gleichzeitige Ketten. Stattdessen sagt man in der Gruppe Bescheid.
- Andere Datensätze beimischen.
- Der Umbau der API. Er kommt als Teil 2, während der Hauptlauf rechnet.
- Notebooks.

Als Fehlschlag gilt, auch wenn alles läuft:

- Ein Abbruch kostet mehr als 30 Minuten Training.
- Ein fortgesetzter Lauf rechnet auf der CPU andere Gewichte als ein Lauf am Stück.
- Die Kette schickt nach einem Fehler neue Jobs ab.
- Gewichte, Token-Dateien, Daten oder Namen und Pfade einer Person landen im Repo.
- Eine bestehende Config aus `configs/` lädt nicht mehr oder rechnet anders.

## Rahmenbedingungen

- Umgesetzt und getestet wird lokal auf der CPU, die Cluster sind zu.
- torch 2.14.1, tiktoken 0.14.0 und wandb 0.28.1 bleiben fest. Es kommt keine neue Abhängigkeit dazu.
- Die Regeln aus Woche 4 bis 6 gelten weiter: keine Defaults für Hyperparameter, `train()` bleibt frei von W&B, Tests laufen auf der CPU in Sekunden.
- **bwUniCluster 3.0**, Login `uc3.scc.kit.edu`, nur aus dem BelWü-Netz:
  - `gpu_h100` hat vier H100 pro Knoten, höchstens 72 h und 12 Knoten pro Job. `--mem` lässt man laut Wiki weg.
  - Die CPU-Partition `cpu` hat 96 Kerne pro Knoten und höchstens 72 h.
  - Auf dem Login-Knoten sind nur kurze, leichte Aufgaben erlaubt. Die Dev-Queue ist ausdrücklich nicht für Job-Ketten da.
  - Ein Workspace lebt 60 Tage und lässt sich dreimal verlängern, aber nur von der Person, die ihn angelegt hat. Workspaces haben kein Backup.
- **DACHS** (`gpu1`): eine L40S mit 48 GB pro Knoten, höchstens 72 h, keine CPU-Partition. Nur zum Ausweichen.
- Ob die Rechenknoten ins Internet kommen, zeigt der erste Job mit `slurm/check.sbatch`. Ohne Internet läuft W&B mit `WANDB_MODE=offline`, das gibt es schon.
- Ob ein Job selbst `sbatch` aufrufen darf, steht nicht im Wiki. Das zeigt der Smoke-Test der Kette. Geht es nicht, schickt man jeden Job von Hand ab, mit demselben Befehl.
- Git: Commits ohne Co-Autor- und Session-Zeilen. Umgesetzt wird auf `feature/hauptlauf`.

## Was gebaut wird

### 1. Modell `GPTModelV3`

Eine neue Klasse in `model.py` mit festem Qwen3-Block. `GPTModel` und `GPTModelV2` bleiben, wie sie sind.

- RoPE statt Positions-Tabelle.
- QK-Norm: eine RMSNorm über die Kopfbreite auf Q und K, vor RoPE.
- GQA über `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)`. So bleibt FlashAttention.
- RMSNorm vor Attention und Feed-Forward und am Ende.
- SwiGLU im Feed-Forward.
- Kein Bias und kein Dropout.
- `out_head` teilt die Gewichte mit dem Embedding.
- Initialisierung wie GPT-2: Standardabweichung 0,02, die Ausgabe-Projektionen geteilt durch die Wurzel aus `2 · n_layers`.

`[model]` hat für diese Klasse die Schlüssel `vocab_size`, `context_length`, `emb_dim`, `n_layers`, `n_heads`, `n_kv_heads`, `head_dim`, `ffn_dim` und `rope_theta`. Welche Schlüssel erlaubt sind, hängt also von `model_class` ab. Die alten Klassen behalten ihre.

Der Hauptlauf hat 36 Layer, Breite 1536, 12 Q- und 4 KV-Köpfe mit Breite 128 und SwiGLU mit 4096. Das sind 0,98 Mrd. Parameter.

### 2. Daten

1. **Laden** auf dem Login-Knoten mit `hf download` aus `huggingface-hub`, ohne neuen Code:
   - fürs Training die 40 Dateien `sample/100BT/00[0-3]_*.parquet` aus FineWeb-Edu, je rund 2,15 GB, zusammen 86 GB und rund 30 Mrd. Tokens
   - dazu die 20 Dateien `data/train-000[01]?-of-00100.parquet` aus `HuggingFaceFW/dclm_100BT-shuffled`, je rund 2,8 GB, zusammen 56 GB und rund 21 Mrd. Tokens. Die Dokumente dort sind schon gemischt, die ersten 20 Dateien sind also eine Zufallsauswahl.
   - für die Validierung die Datei `sample/100BT/013_00009.parquet` aus FineWeb-Edu

   Das sind rund 50 Mrd. Tokens, 60 % FineWeb-Edu und 40 % DCLM. Das Budget von 40 Mrd. Tokens nimmt daraus zufällige Fenster. Das Verhältnis kommt von SmolLM2 ([Paper](https://arxiv.org/abs/2502.02737), Tabelle 1, Modelle mit 1,7 Mrd. Parametern und je 350 Mrd. Tokens): Gegenüber FineWeb-Edu allein verlor die Mischung wenig Schulwissen (MMLU 37,0 statt 37,5, ARC 56,0 statt 57,5) und gewann Alltagswissen (HellaSwag 62,2 statt 60,1, CommonsenseQA 38,5 statt 36,2). DCLM wurde mit einem Klassifikator ausgewählt, der auf Instruktionsdaten und Antworten aus r/ExplainLikeImFive trainiert ist, und enthält deshalb mehr Frage-Antwort-Text. Beide Datensätze laden ohne Anmeldung und stehen unter ODC-By.

   Soll das Budget später wachsen, lädt man weitere Dateien aus beiden Quellen im selben Verhältnis und tokenisiert erneut.
2. **Tokenisieren** mit dem neuen Befehl `python -m infm_sota2 prepare-tokens --train <Glob> [<Glob> …] --val <Datei> --out <Ordner>`. Mit zwei Mustern tokenisiert ein Job FineWeb-Edu und DCLM in denselben Ordner. Trifft ein Muster keine Datei, bricht der Befehl ab, damit nicht still eine Quelle fehlt. Er läuft als CPU-Job über `slurm/prepare-tokens.sbatch` auf der Partition `cpu`.
   - Jedes Dokument wird tokenisiert, danach kommt ein `<|endoftext|>`.
   - Aus jeder Parquet-Datei wird eine `.bin`-Datei mit gleichem Namen und den Tokens als rohe `uint16`, das sind 2 Byte pro Token, zusammen rund 100 GB. Die Validierungsdatei wird zu `val.bin`.
   - Jede Datei wird stückweise nach Row-Groups gelesen, damit der Speicher klein bleibt. Mehrere Prozesse arbeiten parallel, einer pro Datei.
   - Eine Datei wird erst unter einem temporären Namen geschrieben und am Ende umbenannt. Ein zweiter Aufruf überspringt fertige Dateien.
3. **Lesen im Training** über eine Memory-Map, ohne die Dateien in den RAM zu laden.
   - Ein Trainingsbeispiel ist ein Fenster aus `seq_len + 1` Tokens innerhalb einer Datei.
   - Die Fenster werden einmal mit dem Seed gemischt. Der Lauf merkt sich die Anzahl der gesehenen Fenster sowie Namen und Größen der Trainingsdateien. Später hinzugefügte Dateien werden separat gemischt und angehängt. Deshalb müssen beide Quellen vor dem ersten Start fertig sein, sonst käme DCLM erst am Ende dran. So sieht jede Zahl von GPUs dieselben Daten, und Fortsetzen springt an diese Stelle.
   - Reicht das Budget über die vorhandenen Fenster hinaus, bricht der Lauf vor dem Start ab, statt Daten still zu wiederholen.

### 3. Training: `python -m infm_sota2 pretrain`

Ein eigenes Modul `pretrain.py` mit eigener Config, weil die bestehende Schleife in `loop.py` nach Epochen zählt. Sie bleibt für Woche 6 und das Instruct-Tuning. Die Config:

```toml
name = "hauptlauf"
group = "hauptlauf"
seed = 1234
model_class = "GPTModelV3"

[data]
tokens = "tokens/hauptlauf"   # relativ zum Datenordner, FineWeb-Edu und DCLM
seq_len = 2048

[model]
vocab_size = 50257
context_length = 2048
emb_dim = 1536
n_layers = 36
n_heads = 12
n_kv_heads = 4
head_dim = 128
ffn_dim = 4096
rope_theta = 10000.0

[train]
tokens = 40_000_000_000   # Budget beim ersten Start, danach steht es in last.pt
batch_size = 512          # Sequenzen pro Schritt über alle GPUs, 1,05 Mio. Tokens
micro_batch_size = 8      # Sequenzen pro GPU und Vorwärtsschritt
learning_rate = 3e-4
min_lr_ratio = 0.1
warmup_steps = 2000
decay_fraction = 0.2
weight_decay = 0.1
beta2 = 0.95
grad_clip = 1.0
precision = "bf16-mixed"
compile_backend = "inductor"
fused_adamw = true
log_every = 10            # Schritte
eval_every = 1000         # Schritte
eval_tokens = 20_000_000
checkpoint_minutes = 30
```

- **Gradient Accumulation:** Sie ergibt sich als `batch_size / (micro_batch_size · GPUs)` und muss aufgehen. Während der Accumulation läuft DDP mit `no_sync`. `micro_batch_size` hängt von der GPU ab und lässt sich mit `--micro-batch-size` beim Abschicken ändern.
- **Lernrate (WSD):** Warmup über `warmup_steps`, dann konstant. Über die letzten `decay_fraction` der Schritte fällt sie linear auf `min_lr_ratio · learning_rate`.
- **Optimizer:** AdamW, Weight Decay nur auf Matrizen, nicht auf Norms.
- **Prüfung:** Alle `eval_every` Schritte wird der Validierungs-Loss auf den ersten `eval_tokens` Tokens von `val.bin` berechnet.
- **Logging nach W&B** in die Gruppe `group` aus der Config:
  - alle `log_every` Schritte `train/loss`, `train/lr` und `train/grad_norm`, bei jeder Prüfung `val/loss`
  - `throughput/tokens_per_second` und `tokens_seen`
- **Logging in die Log-Datei:** Rang 0 schreibt die Zeilen, W&B zeigt sie auch unter „Logs“.
  - Beim Start eine Zeile mit GPUs, Accumulation und Budget. Dazu steht dort, ob der Lauf neu startet oder ab welchem Schritt er fortsetzt (`Fortgesetzt bei Schritt …`).
  - Bei jeder Prüfung eine Zeile mit Schritt, Tokens, Zug- und Validierungs-Loss, Tokens/s und der geschätzten Restzeit (`noch ca. 17 h`).
  - Am Ende eine Zeile mit dem Grund: `Pausiert (Frist)`, `Angehalten (STOP)` oder `Fertig (Budget erreicht)`.
- **Fehler:** Wird der Loss NaN, endet der Lauf mit Fehler, und der letzte Stand bleibt liegen.
- **Budget erreicht:** Dann entsteht die Datei `DONE`.

### 4. Checkpoint und Fortsetzen

Alles eines Laufs liegt unter `$SOTA2_CHECKPOINT_DIR/<name>/`. Ohne die Variable ist das `checkpoints/` im Klon, wie bisher.

- **`last.pt`:** Gewichte unter dem Schlüssel `model_state_dict` wie bisher. Dazu kommen Optimizer, Schritt, gesehene Fenster, das aktuelle Budget, der Beginn des Abfalls, falls er schon begonnen hat, Config, W&B-Run-ID und Git-Commit. Bei 1 Mrd. Parametern sind das rund 12 GB. Weil der Schlüssel gleich bleibt, laden `serve` und das Instruct-Tuning die Datei mit dem vorhandenen `load_checkpoint`.
- **Wann gesichert wird:** alle `checkpoint_minutes` Minuten, vor der Frist und am Ende, dazu direkt nach dem Start, wenn `--tokens` das Budget ändert. Sonst schreibt ein Job ohne Schritt nichts. Es schreibt nur Rang 0, erst in eine temporäre Datei, die mit `fsync` auf die Platte kommt, dann wird umbenannt. Ein Abbruch beim Schreiben zerstört also nie den letzten Stand.
- **Fortsetzen:** `pretrain --resume auto` setzt fort, wenn `last.pt` da ist, sonst beginnt der Lauf neu. Die gespeicherte und die neue Config müssen gleich sein. Ausnahmen sind `micro_batch_size`, `compile_backend`, `eval_every`, `log_every`, `checkpoint_minutes` und `train.tokens`, das nach dem Start nicht mehr gilt. Sonst bricht der Start ab und nennt die abweichenden Schlüssel. Die Zahl der GPUs darf sich ändern.
- **Budget ändern:** nur mit `--tokens <Zahl>` beim Abschicken. Der neue Wert kommt in `last.pt` und gilt auch für alle Nachfolger.
  - Läge der Beginn des Abfalls mit dem neuen Budget schon hinter dem aktuellen Schritt, beginnt der Abfall sofort und läuft bis zum neuen Budget.
  - Hat der Abfall schon begonnen, bleibt sein Beginn fest, und ein höheres Budget ist nicht mehr erlaubt. Ein kleineres schon. Mit einem höheren Budget rückte das Ende nach hinten, und die Lernrate spränge nach oben.
- **W&B:** Der Run läuft mit derselben ID weiter, auch wenn eine andere Person fortsetzt.
- **Gemeinsamer Workspace:** Eine Person legt ihn an und gibt allen, auch sich selbst, mit `setfacl` Lese- und Schreibrechte, auch für später angelegte Dateien. Jede Person setzt `SOTA2_DATA_DIR` und `SOTA2_CHECKPOINT_DIR` in ihrer `~/.bashrc`. Die Befehle stehen in der Anleitung, Namen und Pfade bleiben aus dem Repo.

### 5. Slurm-Kette: `slurm/pretrain.sbatch`

Voreingestellt sind `--job-name=sota2-pretrain`, `--output=logs/%x-%j.out`, `--partition=gpu_h100`, `--ntasks-per-node=1`, `--gres=gpu:4`, `--cpus-per-task=96`, `--time=72:00:00`, `--mail-type=FAIL` und kein `--mem`. Für DACHS stehen die anderen Optionen in der Anleitung. Abgeschickt wird so:

```bash
sbatch --nodes=2 --mail-user="$SOTA2_MAIL" slurm/pretrain.sbatch --config configs/hauptlauf.toml
```

Ablauf eines Jobs:

1. Gibt es `DONE` oder `STOP`, gibt der Job eine Zeile mit dem Grund aus, `Fertig (Budget erreicht)` oder `Angehalten (STOP)`, und endet sofort.
2. Das Skript ruft immer `pretrain --resume auto` auf, mit allen Argumenten von `sbatch`. Es liest das Ende des Jobs mit `squeue -h -j $SLURM_JOB_ID -o %e`. Es gibt `pretrain` eine Frist `SOTA2_STOP_MINUTES` Minuten davor mit, Standard 20. Vor jedem Schritt prüft Rang 0, ob die Frist um ist oder die Datei `STOP` da ist, und teilt das allen Rängen mit. Dann sichern alle und enden mit Exit-Code 0.
3. Danach entscheidet das Skript:
   - Exit-Code nicht 0: keinen Nachfolger. Slurm schickt die Mail für den Fehler.
   - `DONE` oder `STOP` da: keinen Nachfolger.
   - sonst: den Nachfolger mit `sbatch --dependency=afterany:$SLURM_JOB_ID` abschicken. Er bekommt dieselbe Partition, Knotenzahl, dieselben GPUs und Kerne pro Knoten, dasselbe Zeitlimit, `--mail-user="$SOTA2_MAIL"` und dieselben Argumente.
4. Zwei Bremsen:
   - Kommt die Frist vor dem ersten Schritt, endet der Job mit Fehler. Kein Fehler ist ein Job ohne Schritt aus einem dieser Gründe:
     - Das Budget ist beim Start schon erreicht: `DONE` schreiben, Exit-Code 0.
     - `STOP` liegt schon vor dem ersten Schritt da, etwa weil es jemand während des Ladens angelegt hat: `Angehalten (STOP)` ausgeben, Exit-Code 0.
   - Nach 5 Jobs schickt die Kette keinen Nachfolger mehr. Das fängt zum Beispiel eine Kette ab, die immer wieder pausiert, ohne fertig zu werden.

Anhalten von Hand geht mit der Datei `STOP` im Lauf-Ordner. Weiter geht es, indem man `STOP` löscht und neu abschickt, sobald kein Job des Laufs mehr rechnet oder wartet.

Die Frist kommt aus `squeue` und nicht aus `--signal`, weil ein Signal erst durch `srun` und `torchrun` müsste. Das ist fehleranfälliger.

`slurm/prepare-tokens.sbatch` heißt `sota2-prepare` und läuft auf `cpu` mit einem Knoten, 96 Kernen und `--time=06:00:00` und gibt seine Argumente an `prepare-tokens` weiter. `slurm/check.sbatch` und `slurm/train_instruct.sbatch` bleiben, wie sie sind. Auf dem bwUniCluster überschreibt man ihre Partition beim Abschicken.

### 6. Instruct-Tuning ab eigenem Checkpoint

- `scripts/train_instruct.py` bekommt `--init <Datei>` und lädt damit die Gewichte aus `last.pt`.
- `configs/instruct-hauptlauf.toml` hat dasselbe `[model]` wie `hauptlauf.toml` und `seq_len` 2048. Startwerte: smol-smoltalk, eine Epoche, Lernrate 2e-5. smol-smoltalk ist die Teilmenge von SmolTalk, mit der Hugging Face SmolLM2-360M und -135M trainiert hat: kürzere Gespräche, kein Function Calling, keine schwere Mathematik ([Datensatz](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)). Das große SmolTalk ist für SmolLM2-1.7B gedacht. Unser Modell sieht nur 40 Mrd. Tokens, SmolLM2-360M sah 4 Billionen, unseres dürfte also eher schwächer sein. Vergleichszahlen zwischen beiden Datensätzen gibt es nicht.
- Es nutzt weiter `train()` aus `loop.py` und speichert den besten Stand nach Validierungs-Loss unter `$SOTA2_CHECKPOINT_DIR`.
- Zwei kleine Fixes, weil dieser Weg sie braucht:
  - Am Ende einer Epoche wird validiert, auch wenn der letzte Schritt ein Log-Schritt war. Sonst fehlt bei einer Epoche der letzte Stand.
  - `--mini` mit `configs/smoke-cpu.toml` läuft wieder. Das braucht der lokale Test.
- Das Chat-Format bleibt `### System:`, `### User:` und `### Assistant:` mit `<|endoftext|>` nach jeder Antwort. Die API muss vor der Arena genau so tokenisieren. Das ist Teil 2.

### 7. Configs

- `configs/hauptlauf.toml`, wie oben.
- `configs/smoke-pretrain.toml`: dasselbe Modell, verkleinert, mit einem Budget weit über einen 15-Minuten-Job hinaus. Der Smoke-Test der Kette pausiert einmal, setzt im zweiten Job fort und endet dort mit `STOP`. `DONE` prüfen die lokalen Tests.
- `configs/instruct-hauptlauf.toml`, wie oben.

### 8. Tests

Alle laufen auf der CPU in Sekunden:

1. **`GPTModelV3`:**
   - Formen und Parameterzahl stimmen.
   - Mit `n_kv_heads == n_heads` rechnet die Attention wie normale Multi-Head-Attention.
   - Bei RoPE hängt der Score zwischen zwei Positionen nur von ihrem Abstand ab.
   - RoPE dreht um den erwarteten Winkel: Mit `head_dim=2` wird `[1, 0]` an Position 3 zu `[cos 3, sin 3]`.
   - `out_head.weight` ist dasselbe Tensor-Objekt wie das Embedding.
2. **Configs:** Jede Config in `configs/` lädt weiter. Unbekannte und fehlende Schlüssel melden sich je nach Modellklasse.
3. **`prepare-tokens`** auf Mini-Parquet:
   - Dekodiert ergibt sich der Text mit `<|endoftext|>` zwischen den Dokumenten.
   - Ein zweiter Aufruf überspringt fertige Dateien.
4. **Daten pro Schritt** sind bei einem und bei zwei Prozessen dieselben.
5. **Fortsetzen ist exakt:** 6 Schritte am Stück ergeben dieselben Gewichte wie 3 Schritte plus 3 nach dem Fortsetzen.
6. **Accumulation:** Mikro-Batch 2 gibt dieselben Gradienten wie Mikro-Batch 8, bis auf Rundung.
7. **Lernrate:**
   - Die Eckpunkte stimmen.
   - `--tokens` mit einem kleineren Budget startet den Abfall sofort.
   - Nach Beginn des Abfalls bleibt sein Beginn fest, auch mit einem kleineren Budget.
   - Nach Beginn des Abfalls bricht ein höheres Budget den Start ab.
   - Ein Fortsetzen ohne `--tokens` behält das gespeicherte Budget.
8. **Frist und `STOP`** führen zu einer Sicherung und Exit-Code 0. Kommt die Frist vor dem ersten Schritt, gibt es Exit-Code 1. Ist das Budget beim Start schon erreicht, gibt es `DONE` und Exit-Code 0. Liegt `STOP` vor dem ersten Schritt da, gibt es `Angehalten (STOP)` und Exit-Code 0.
9. **Die Bash-Logik in `pretrain.sbatch`** schickt den Nachfolger nur im richtigen Fall, mit denselben Ressourcen und Argumenten und höchstens fünfmal. Findet der Job beim Start `DONE` oder `STOP`, gibt er die Zeile mit dem Grund aus und startet nichts. Getestet wird mit einem falschen `sbatch` und `squeue` im `PATH`.

Dazu ein Durchlauf von Hand vor dem Merge: ein Mini-Lauf auf der CPU, angehalten mit `STOP`, fortgesetzt, fertig mit `DONE`.

### 9. Doku

- [docs/hauptlauf.md](../hauptlauf.md) mit drei Anleitungen: Workspace einrichten, Hauptlauf starten, W&B beobachten und reagieren. Sie steht schon als Entwurf. Die Umsetzung muss zu ihr passen. Ändert sich ein Befehl, ändert sich die Anleitung mit.
- `docs/code.md` und die README bekommen je einen Verweis.

## Was der Umsetzer entscheidet

- Aufteilung in Funktionen und deren Namen, solange Befehle, Config-Schlüssel und Metriken wie oben heißen.
- Wie RoPE und die Memory-Map umgesetzt sind, ohne neue Abhängigkeit.
- Wie viele Prozesse `prepare-tokens` nutzt.
- Die Größen in `smoke-pretrain.toml` und in den Test-Configs.

## Nachtrag vom 24.12.2026: Verlängerung

Job 1 pausierte am 24.12. bei Schritt 28 835 nach 30,2 Mrd. Tokens, mit rund 0,42 Mrd. Tokens pro Stunde. Mit 40 Mrd. wäre das Pre-Training am 26.12. fertig. Bis zur Arena am 06.01. bleibt mehr Zeit, deshalb wächst das Budget auf 80 Mrd. Tokens, noch bevor der Abfall beginnt.

- **Daten:** Die 51 Mrd. Tokens reichen dafür nicht. Statt neue Dateien zu laden und zu tokenisieren, kommt ein zweiter Durchgang durch dieselben, mit Links `pass2-*` ([hauptlauf.md, 2.8](../hauptlauf.md#28-verlängern)). Neue Dateien hätten vor dem Start von Job 2 fertig sein müssen: Job 2 läuft über die 51 Mrd. hinaus, nimmt neue Dateien aber nur beim Start. Bis zu vier Durchgänge sind fast so gut wie neue Daten ([Muennighoff et al. 2023](https://arxiv.org/abs/2305.16264)). Die Regel aus Abschnitt 2 gilt weiter: Ohne die Links bricht ein zu großes Budget vor dem Start ab, Daten werden nie still wiederholt.
- **Warum 80 Mrd.:** Job 2 endet nach 72 Stunden bei rund 60 Mrd. Job 3 braucht für den Rest rund 46 Stunden und behält rund 25 Stunden Reserve, bei 85 Mrd. wären es nur rund 13. Reicht die Reserve nicht, braucht es einen vierten Job und damit wohl einen Tag mehr Warteschlange. Grob nach Chinchilla brächten die 5 Mrd. mehr nur noch rund 0,006 im Loss.
- **Ablauf:** Der Abfall beginnt bei Schritt 61 034 (64 Mrd. Tokens), das Ende ist Schritt 76 293. Das Budget steht per `scripts/raise_budget.py` in `last.pt`, so behält der wartende Job 2 seinen Platz. Das Instruct-Tuning wartet mit `SOTA2_WAIT_FOR_DONE=1` in der Warteschlange und rechnet erst nach `DONE`. `slurm/wandb-live.sh` startet auf dem Login-Knoten den Live-Sync für jeden neuen Job.
