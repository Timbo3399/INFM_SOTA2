# gpu8-Testlauf: nur 12.000 Tokens/s

**Stand:** 2026-12-03, Branch `docs/performance-problems` auf Basis von `week/08` (e28e499).
**Anlass:** Ein Testlauf auf dem `gpu8`-Knoten (8x NVIDIA H100 SXM5, NVLink) hat nur
ca. **12.000 Tokens/s** gemessen.

Dieser Branch enthält nur dieses Dokument. Es wurde kein Produktivcode geändert.

**Kurzfassung (nach Auswertung des echten Laufs):** Die 12.000 Tokens/s sind ein
echter Trainingsdurchsatz, keine Wanduhr-Verzerrung durch `torch.compile` oder
Validierung. Der Lauf ist außerdem **nicht** an der lokalen Batchgröße 1 gescheitert
(sie war 16). Die W&B-Systemmetriken des Laufs zeigen eine klare Ursache:
**GPU 7 auf `gpu801` lief thermisch gedrosselt mit ca. 345–675 MHz bei 86–89 °C,
während die übrigen sieben GPUs mit ca. 1980 MHz bei 38–68 °C liefen.** In einem
synchronen DDP-Lauf wartet jeder Schritt auf die langsamste GPU; die GPUs 0–6 waren
in ca. 80 % der Messpunkte im Leerlauf (ca. 150 W), während GPU 7 noch rechnete.
Damit ist GPU 7 der Flaschenhals des gesamten Jobs. Details in Abschnitt 0.

Ohne Log (`output.log` fehlt im W&B-Run) bleibt ein kleiner Rest unsicher. Die
weiteren Punkte ab Abschnitt 1 sind nach Wahrscheinlichkeit sortiert, jeweils mit
Prüfung und kurzer Lösung.

---

## 0. Auswertung des konkreten Laufs `puzifsq5` (Nachtrag)

Dieser Abschnitt wurde nach dem ursprünglichen Dokument ergänzt, nachdem die
W&B-Daten des Laufs vorlagen. Quelle: `wandb.Api().run(...)`, Run
`/hochschule-offenburg/SOTA_2/runs/puzifsq5`, Config, Summary, History und
`run.history(stream="system")`.

**Eckdaten des Laufs**

| Feld | Wert |
|---|---|
| Host / Partition | `gpu801`, `gpu8`, 8x `NVIDIA H100 80GB HBM3` |
| Kommando | `-m infm_sota2.cluster.train --config configs/custom-small.toml --resume checkpoints/runs/custom-small-gpus2.pth` |
| Git-Commit | `c705a33` (Branch `new/artur`), also **nicht** `week/08` |
| Modell | GPT-2 Small, `seq_len=256`, `bf16-mixed`, `inductor`, fused AdamW |
| Batch | global 128, **lokal 16**, `world_size=8` |
| Dauer / Schritte | 4831 s, 1500 Schritte, 49,15 Mio. Tokens, `epoch=0.53` |
| Gemessen | `throughput/tokens_per_second = 12701.67` (W&B-Median, ohne Compile/Validierung) |
| Slurm | `cpus_per_task=8`, `job_cpus_per_node=8`, `mem_per_node=67584` (66 GB), `ntasks_per_node=1` |

Der Wert `12701.67` ist bereits der um `world_size` korrigierte **Steady-State**-
Durchsatz (das erste Intervall mit `torch.compile` und alle Validierungen sind
ausgeschlossen). Bei 4096 Tokens pro lokaler Batch ergibt das
**~2,58 s pro Trainingsschritt**. Das ist die Zahl, die erklärt werden muss.

**Befund A (bestätigt): GPU 7 ist thermisch gedrosselt und bremst alle aus**

Aus `run.history(stream="system")` (243 GPU-Messpunkte über den Lauf):

| GPU | Ø smClock | Ø Temperatur | Ø Leistung | Ø `smActive` | Ø `pipeTensorActive` |
|---:|---:|---:|---:|---:|---:|
| 0 | 1960 MHz | 44 °C | 260 W | 28 % | 0,27 % |
| 1 | 1961 MHz | 42 °C | 263 W | 29 % | 0,28 % |
| 2 | 1963 MHz | 45 °C | 261 W | 29 % | 0,28 % |
| 3 | 1959 MHz | 42 °C | 263 W | 29 % | 0,28 % |
| 4 | 1961 MHz | 46 °C | 265 W | 29 % | 0,29 % |
| 5 | 1964 MHz | 44 °C | 263 W | 29 % | 0,28 % |
| 6 | 1960 MHz | 44 °C | 266 W | 29 % | 0,28 % |
| **7** | **447–507 MHz** | **87 °C** | 198 W | **91 %** | **1,5 %** |

GPU 7 lief über den gesamten Lauf bei **345–675 MHz** (Median 375 MHz), also
etwa **19–25 % des Normal-Takts**, und lag dauerhaft bei **86–89 °C**. Das ist
thermisches Throttling (H100 drosselt in diesem Bereich). Die anderen GPUs lagen
bei 1980 MHz und 38–68 °C. Ein so heißer Chip bei so niedrigem Takt ist ein
Hardware-/Kühlungsproblem des Knotens, nicht des Codes.

Weil DDP nach jedem Optimizer-Schritt all-reduced und synchronisiert, kann der Job
nie schneller sein als GPU 7. Die Messpunkte bestätigen das Muster: In den
„Low-Power“-Samples (198 von 243) lagen die GPUs 0–6 bei ca. 150 W und fast ohne
Rechenlast, während GPU 7 weiter rechnete (`smActive` 89 %, `pipeFp32Active` 64 %).
Die sieben gesunden GPUs warteten also auf die eine gedrosselte.

**Befund B (bestätigt): Die Zahl ist kein Messartefakt**

W&B `throughput/tokens_per_second` enthält weder `torch.compile` noch Validierung
(beides ist im Code ausgeschlossen). Der Wert ist damit ein echter
Trainingsdurchsatz. Die Hypothese „12k ist nur Wanduhr inkl. Compile“ aus
Abschnitt 3.1 trifft für diesen Lauf **nicht** zu.

**Befund C (bestätigt): Lokale Batch war 16, nicht 1**

`batch_size=128`, `world_size=8` ⇒ lokal 16. Die Hypothese „lokale Batch 1“ aus
Abschnitt 3.2 trifft für diesen Lauf **nicht** zu. Der Lauf war außerdem
Pre-Training (`cluster.train`, `train-*.parquet`, Resume von `custom-small-gpus2`),
kein Instruction-Tuning; die Recompile-Hypothese aus Abschnitt 3.4 entfällt.

**Befund D (Mitverursacher): zu wenig CPU und Speicher für 8 Ränge**

Slurm hat dem Job nur **8 CPUs und 66 GB RAM** für 8 Prozesse gegeben
(`cpus_per_task=8`, `job_cpus_per_node=8`, `trtres_per_task=cpu=8`). Jeder Rang hat
damit effektiv einen Kern für DataLoader, `torch.compile`-Worker und NCCL-Threads.
W&B meldet im Prozess nur ~26 Threads und ~11 % Gesamt-CPU-Auslastung, aber auf
8 Kernen ist das bereits Sättigung. Das ist kein alleiniger Grund für 2,58 s/Step,
macht den Straggler-Effekt aber schlimmer.

**Befund E (Mitverursacher im Code): voller FP32-Logit-Kopie pro Schritt**

`batch_loss` macht `logits.flatten(0, 1).float()` (`training/loop.py`). Das
materialisiert jeden Schritt eine zusätzliche FP32-Kopie der Logits
(16 × 256 × 50257 × 4 Byte ≈ **823 MB**) und erklärt einen Teil der ~23 GB
GPU-Speicher pro Rang. `F.cross_entropy` akzeptiert die Logits direkt; der
`.float()`-Cast ist für bf16-Training nicht nötig.

**Empfehlung aus Befund A–E**

1. **Vom Knoten `gpu801` weggehen bzw. GPU 7 ausschließen.** Job mit
   `--exclude=gpu801` neu starten oder den Admin auf die dauerhaft 87 °C heiße
   GPU 7 hinweisen. Vor dem Start immer prüfen:
   `nvidia-smi -q -d CLOCK,TEMPERATURE,POWER` und `nvidia-smi topo -m`.
2. **Mehr Ressourcen anfordern:** für 8 GPUs mindestens
   `--cpus-per-task=64` (besser 128) und `--mem=0` bzw. ≥ 512 GB.
3. **`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`** setzen, damit 8 Ränge sich nicht
   gegenseitig die wenigen Kerne wegnehmen.
4. Den `.float()`-Cast in `batch_loss` entfernen (bzw. `F.cross_entropy` direkt
   auf den bf16-Logits rechnen lassen) — das ist eine Code-Änderung und daher hier
   nur als Empfehlung, nicht umgesetzt.
5. Nach dem Wechsel auf einen gesunden Knoten denselben Lauf wiederholen und
   `throughput/tokens_per_second` mit dem Wert hier vergleichen.

> **Hinweis:** Das ursprüngliche Dokument unten wurde vor Kenntnis dieses Laufs
> geschrieben. Die Abschnitte 1–6 bleiben als allgemeine Checkliste nützlich, aber
> die auf diesen Lauf bezogenen Hypothesen (Wanduhr, lokale Batch 1,
> Instruct-Recompiles) sind durch Befund B–D widerlegt.

---

## 1. Zuerst klären: welche 12.000 Tokens/s sind das?

Es gibt im Projekt mehrere Zahlen, die ähnlich heißen, aber unterschiedlich viel
enthalten:

| Zahl | Wo | Enthält |
|---|---|---|
| `result.tokens_per_second` | Ergebnis-JSON | Median der Trainingsintervalle. Das **erste** Intervall (mit `torch.compile`) und jede Validierung sind ausgeschlossen (`src/infm_sota2/loop.py:127-179, 218-224`). |
| `result.tokens_seen / fit_seconds` | Ergebnis-JSON | Wanduhr. `fit_seconds` läuft ab vor `fit` und enthält Compile, alle Validierungen und Checkpoints (`src/infm_sota2/train.py:147-161`). |
| `throughput/tokens_per_second` | W&B | Wie `result.tokens_per_second`, bereits mit `world_size` multipliziert (`src/infm_sota2/train.py:265-273`). |
| Augenscheinlich „Tokens/s“ | eigenes Skript | Oft `tokens_seen / fit_seconds` oder aus der W&B-Historie. |

**Beispiel:** Eine LOTR-Epoche hat ca. 536.346 Tokens. 12.000 Tokens/s x 45 s
ergeben ziemlich genau eine Epoche. Ein Testlauf mit 30-60 s Compile-Zeit und
wenigen Validierungen kommt bei `tokens_seen / fit_seconds` also fast zwangsläufig
auf ~12.000, obwohl der Trainingsschritt selbst viel schneller ist.

**Prüfung:** In der JSON-Datei beide Werte nebeneinander legen:

- `result.tokens_per_second`
- `result.tokens_seen / fit_seconds`

**Sofort-Lösung:** Für Skalierung und MFU nur `result.tokens_per_second` verwenden.
Die Wanduhr getrennt als `fit_seconds` berichten und bei kurzen Läufen nicht als
Throughput interpretieren. `torch.compile` braucht auf 8 Prozessen leicht
30-90 s; das ist kein Trainingsdurchsatz.

Falls `result.tokens_per_second` selbst 12.000 ist, ist es ein echter
Laufzeitengpass. Dann weiter mit Abschnitt 3.

---

## 2. Erwartungswerte für 8x H100 SXM5 (NVLink)

Modell: GPT-2 Small mit 163 Mio. Parametern (untied Embeddings), `seq_len=256`,
fp32-Gradienten (~650 MB), `bf16-mixed`, `compile`, fused AdamW.
Die Werte sind grobe Erwartungen, keine Messwerte:

| Globale Batch | Lokale Batch | All-reduce/Step | Rechnung/GPU | Step | Tokens/s gesamt | MFU/GPU |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | ~2,5 ms | ~1 ms | ~4-6 ms | ~0,35-0,5 Mio. | ~5-10 % |
| 32 | 4 | ~2,5 ms | ~3,5 ms | ~6-8 ms | ~1,0-1,4 Mio. | ~15-25 % |
| 128 | 16 | ~2,5 ms | ~13 ms | ~15-18 ms | ~1,8-2,2 Mio. | ~25-30 % |

Selbst **eine einzelne H100** sollte bei Batch 8 und 256 Tokens ca.
**300.000 Tokens/s** erreichen. 12.000 Tokens/s liegen also mindestens 25-fach
unter einem einzelnen H100 und 30-190-fach unter dem, was der 8-GPU-Knoten
liefern sollte. Das ist kein normales Skalierungsverhalten, sondern ein Fehler
oder eine falsch interpretierte Messgröße.

Zum Vergleich: `docs/dachs.md` und `docs/cluster-training.md` beschreiben den
gpu8-Knoten ausdrücklich als „nutzen wir nicht“. Es gibt also keine eingespielte
Konfiguration für 8 GPUs auf einem Knoten; `slurm/train.sbatch` ist für gpu1
(1 GPU pro Knoten) gedacht.

---

## 3. Kandidaten, nach Wahrscheinlichkeit

### 3.1 Die 12.000 sind Wanduhr inklusive Compile und Validierung

> **Für `puzifsq5` widerlegt:** W&B zeigt 12.701 Tokens/s als Steady-State-Median
> ohne Compile/Validierung. Siehe Abschnitt 0, Befund B. Der Punkt bleibt als
> allgemeine Prüfung relevant.

**Warum:** `fit_seconds` enthält `torch.compile`, jede Validierung (auf **allen**
Rängen, siehe 4.1) und Checkpoint-Schreiben. `tokens_per_second` enthält das
nicht. Bei einem kurzen Testlauf dominieren diese Posten.

**Prüfung:** `result.tokens_per_second` gegen `result.tokens_seen / fit_seconds`
vergleichen (siehe Abschnitt 1). Im Log nach der Zeit für den ersten
Validierungsschritt und nach `torch.compile` suchen.

**Lösung:** Getrennt berichten. Für Throughput `result.tokens_per_second`
verwenden. Für einen fairen Test mindestens 2 Epochen trainieren und die erste
Validierung/den Compile nicht mitzählen.

### 3.2 Lokale Batchgröße ist 1

> **Für `puzifsq5` widerlegt:** global 128 / 8 Ränge ⇒ lokal 16. Siehe
> Abschnitt 0, Befund C. Der Punkt gilt nur für Läufe mit `batch_size = 8`.

**Warum:** `config.train.batch_size` ist die **globale** Batchgröße
(`src/infm_sota2/config.py:32`). `fit` teilt sie durch `world_size`
(`src/infm_sota2/train.py:214-222`). Mit `batch_size = 8` und 8 Rängen bleibt pro
GPU genau **ein Fenster** pro Schritt. Dann ist der Schritt
kommunikations- und Launch-dominiert: Pro Schritt gehen ~650 MB Gradienten
durch den All-reduce, während pro GPU nur 256 Tokens gerechnet werden.

**Prüfung:** In der JSON-Datei:
`config.train.batch_size / environment.world_size` ausrechnen. Bei 8/8 = 1,
bei 32/8 = 4, bei 128/8 = 16.

**Lösung:** Für 8 GPUs eine globale Batch von mindestens 64-128 verwenden
(lokal 8-16), Lernrate entsprechend anpassen (lineare Regel oder erneut suchen).
Alternativ Gradient Accumulation ergänzen; die gibt es aktuell nicht.
Für den reinen Vergleich erst einmal `batch_size = 128` und `batch_size = 32`
mit derselben Lernrate wie in der Suche messen.

### 3.3 NCCL nutzt nicht NVLink, oder die GPU-Zuteilung ist falsch

**Warum:** Der gpu8-Knoten hat laut bwHPC-Wiki 8x H100 mit SXM5, also NVLink.
Ein All-reduce von ~1,1 GB pro Rang sollte dort wenige Millisekunden brauchen.
12.000 Tokens/s bei lokaler Batch 1 entsprechen ca. 170 ms pro Schritt. Das
passt zu einem All-reduce mit nur ~6-7 GB/s, also z. B. PCIe/Fallback statt
NVLink, oder zu 8 Prozessen auf weniger als 8 GPUs.

Typische Auslöser:

- `--gres=gpu:8` fehlt oder `SLURM_GPUS_ON_NODE` ist nicht 8.
- `CUDA_VISIBLE_DEVICES` enthält nur eine GPU.
- Container/cgroup verbietet P2P oder Shared Memory
  (`NCCL_P2P_DISABLE=1`, `NCCL_SHM_DISABLE=1`).
- MIG-Slices statt voller GPUs (`nvidia-smi -L` zeigt `MIG ...`).
- Der Job hat nur 1 GPU bekommen, `torchrun` startet trotzdem 8 Prozesse.
- `--ntasks-per-node=8` zusätzlich zu `--nproc-per-node=8` gestartet, also
  64 Prozesse auf 8 GPUs. Dann ist `world_size=64` und pro GPU laufen 8
  Prozesse. Das ist ein extremer Bremser.

**Prüfung:**

- JSON: `environment.world_size`, `environment.gpu`, `environment.host`.
- Log: `Rang x von y` (aus `check.py`) und die Prozessliste.
- `scontrol show job <id>` und `sacct -j <id> --format=JobID,Nodelist,AllocTRES,MaxRSS,Elapsed`.
- `nvidia-smi -L` (MIG?) und `nvidia-smi topo -m` (NVLink/`NV18` vs. `SYS`/`PHB`).
- `nvidia-smi dmon` während des Laufs (Takt, Power, Auslastung).
- `NCCL_DEBUG=INFO` **auch bei einem Knoten** setzen und im Log nach
  `via P2P`, `SHM`, `NVLS`, `Channel` bzw. `Socket` suchen.

**Lösung:** Mit `-p gpu8 --gres=gpu:8 --ntasks-per-node=1` starten und
sicherstellen, dass `SLURM_GPUS_ON_NODE=8` ist. Keine MIG-Slices, keine
doppelten `torchrun`-Starts. `NCCL_DEBUG=INFO` für den Testlauf setzen.
Anschließend einen isolierten All-reduce-Benchmark laufen lassen (Abschnitt 5).

### 3.4 Instruction-Tuning: variable Sequenzlängen lösen `torch.compile`-Recompiles aus

**Warum:** `InstructDataset` speichert Beispiele mit unterschiedlicher Länge
(`src/infm_sota2/instruct.py:108-139`), und `collate_instruct` padet nur auf die
**längste Sequenz im jeweiligen Batch** (`instruct.py:84-105`). Bei lokaler
Batch 1 hat praktisch jeder Batch eine andere Länge. `torch.compile` sieht dann
ständig neue Shapes, kompiliert neu und fällt nach dem Recompile-Limit auf Eager
zurück. Das kann pro Schritt 100-300 ms kosten und genau solche Werte wie 12.000
Tokens/s erzeugen. Bei Pretraining (`BPEDataset`) sind dagegen alle Fenster
exakt `seq_len` lang; dort tritt das Problem nicht auf.

**Prüfung:** War der Lauf `scripts/train_instruct.py` (SmolTalk) oder
Pretraining? Steht in `config.data.file` in der JSON-Datei. Im Log nach
`torch._dynamo`/`recompile`-Warnungen suchen. Testweise
`compile_backend = "none"` setzen: Wird es deutlich schneller, sind es die
Recompiles.

**Lösung:** Alle Instruct-Batches auf eine feste Länge padden (z. B. `seq_len`)
oder nach Länge bucketen, damit `torch.compile` nur wenige Shapes sieht. Für
einen schnellen Test `compile_backend = "none"` oder
`torch._dynamo.config.cache_size_limit` erhöhen. Langfristig: dynamische Shapes
im Dataset vermeiden.

### 3.5 CPU- und Thread-Oversubscription auf einem Knoten mit 8 Prozessen

**Warum:** `slurm/common.sh` setzt weder `OMP_NUM_THREADS` noch
`MKL_NUM_THREADS` oder `torch.set_num_threads`. `--cpus-per-task=16` gilt für
den einen `srun`-Task; die 8 von `torchrun` gestarteten Prozesse erben alle
dieselben 16 CPUs. Jeder Prozess kann zusätzlich viele OpenMP-Threads öffnen.
Das erzeugt Context-Switching und kann Compile, Datensatzaufbau und einzelne
CPU-Operationen stark verlangsamen. Bei gpu8 kommen 8 `torch.compile`-Worker
und 8 Dataset-Kopien dazu.

**Prüfung:** `sacct` MaxRSS, `nproc` im Job, `OMP_NUM_THREADS` im Log.
`ps -eLf` bzw. `top -H` während des Laufs: Sind deutlich mehr Threads als Kerne
aktiv?

**Lösung:** Für GPU-Läufe `OMP_NUM_THREADS=1` und `MKL_NUM_THREADS=1` setzen
(oder 2), `torch.set_num_threads(1)` im Einstieg. Auf gpu8 mehr CPUs und
Speicher pro GPU reservieren, z. B. `--cpus-per-task=96 --mem=0` (oder
mindestens 512G) statt `16`/`64G`. `srun --cpu-bind` prüfen.

### 3.6 Falsche Modell- oder Trainingskonfiguration im Testlauf

**Warum:** 12.000 Tokens/s wären auch mit einer absichtlich langsamen
Konfiguration erklärbar: `model_class = "GPTModel"` (V1 ohne FlashAttention),
`precision = "fp32"`, `compile_backend = "none"` oder ein viel größeres Modell
(GPT-2 Medium/Large). Die erwarteten Werte in Abschnitt 2 gelten nur für
`GPTModelV2`, `bf16-mixed` und `inductor`.

**Prüfung:** In der JSON-Datei unter `config`: `model_class`, `model`,
`train.precision`, `train.compile_backend`, `train.fused_adamw`,
`data.seq_len`.

**Lösung:** Für den Performance-Test `configs/lotr-small-main.toml` bzw. eine
Kopie mit `GPTModelV2`, `bf16-mixed`, `inductor`, `fused_adamw = true` und
`seq_len = 256` verwenden. Kein `GPTModel`/fp32 mit dem gpu8-Lauf vergleichen.

### 3.7 Validierung und Checkpoints dominieren die Wanduhr

**Warum:** Jeder Rang validiert den **kompletten** Validierungsteil
(`src/infm_sota2/train.py:279`, `src/infm_sota2/loop.py:37-55`). Bei
`eval_every` in Schritten und kleinen Batches sind das viele volle Durchläufe.
Zusätzlich schreibt Rang 0 bei jedem neuen Bestwert einen ca. 650-MB-Checkpoint.
Das ist in `fit_seconds`, aber nicht in `tokens_per_second`.

**Prüfung:** Anzahl der `val_losses` in der JSON-Datei, `eval_every`, Dauer pro
Validierung im Log, Schreibzeit des Checkpoints.

**Lösung:** Validierung nur auf Rang 0 (mit Barrier) oder auf die Ränge
verteilt und den Loss per `all_reduce` mitteln. Checkpoints seltener speichern
(z. B. nur am Epochenende) und asynchron schreiben. Für Throughput-Messungen
`eval_every` groß wählen.

### 3.8 Der DataLoader ist es nicht

**Warum:** `BPEDataset` tokenisiert den Text einmal im Konstruktor und hält
`self.tokens` als Tensor (`src/infm_sota2/data.py:194-212`). `__getitem__` ist
nur ein Slice. `InstructDataset` hält die tokenisierten Beispiele ebenfalls im
Speicher (`instruct.py:121-139`). `num_workers=0` ist bei diesen Daten deshalb
kein Engpass; Worker würden die Tensoren sogar durch IPC kopieren.

**Prüfung:** Wenn der Schritt 170 ms braucht, aber `__getitem__` und Collate
zusammen unter 1 ms liegen, ist der DataLoader unschuldig. Das lässt sich mit
einem kurzen `time.perf_counter()` um den DataLoader-Iterator zeigen.

**Lösung:** Nicht an `num_workers` schrauben. Höchstens `pin_memory=True` und
`.to(device, non_blocking=True)` ergänzen, weil die Kopie aktuell synchron ist
(`loop.py:185-186`). Das bringt bei lokaler Batch 1 aber nur wenig.

### 3.9 Nur eine GPU oder zu viele Prozesse

**Warum:** `slurm/train.sbatch` hat `#SBATCH --gres=gpu:1` und
`--partition=gpu1` fest eingebaut (`slurm/train.sbatch:4-9`). Ohne
`-p gpu8 --gres=gpu:8` kann der Job auf einer GPU landen, während der Code
weiterhin von `world_size` aus `torchrun` ausgeht. Umgekehrt startet
`--ntasks-per-node=8` zusammen mit `--nproc-per-node=8` 64 Prozesse.

**Prüfung:** `environment.world_size` in der JSON-Datei. Erwartet: 8.
`SLURM_GPUS_ON_NODE` und `SLURM_NTASKS_PER_NODE` im Job-Log ausgeben lassen.

**Lösung:** Auf gpu8 genau `--nodes=1 --ntasks-per-node=1 --gres=gpu:8` und
`torchrun --nproc-per-node=8` verwenden. `world_size` vor dem Lauf prüfen.

---

## 4. Weitere Probleme im Code und in den Skripten

Diese Punkte sind nicht alle Ursache der 12.000, aber sie verfälschen
Performance-Aussagen oder kosten unnötig Zeit.

| # | Problem | Beleg | Kurze Lösung |
|---|---|---|---|
| 4.1 | Jeder Rang validiert den kompletten Validierungsteil. | `src/infm_sota2/train.py:279`, `loop.py:37-55` | Nur Rang 0 validiert (Barrier) oder Validierung auf die Ränge verteilen und `all_reduce`. |
| 4.2 | `tokens_per_second` ist `median(pro Rang) * world_size`, nicht die Summe der Raten. Bei ungleichen Rängen ist das eine Schätzung. | `loop.py:218-224`, `train.py:291-299` | Globalen Durchsatz aus Schrittzeit auf Rang 0 und globalen Tokens berechnen oder Raten per `all_reduce` summieren. |
| 4.3 | `fit_seconds` enthält Compile, Validierung und Checkpoints; `tokens_per_second` nicht. | `train.py:147-161`, `loop.py:127-179` | Beide Werte getrennt berichten, Compile-Zeit separat messen. |
| 4.4 | Keine Gradient Accumulation; bei 8 GPUs und globaler Batch 8 bleibt lokal 1. | `train.py:214-222` | Accumulation ergänzen oder globale Batch/Lernrate erhöhen. |
| 4.5 | Keine Thread-Limits für mehrere Prozesse pro Knoten. | `slurm/common.sh` | `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)` für GPU-Läufe. |
| 4.6 | `train.sbatch` ist auf gpu1 mit 1 GPU, 16 CPUs und 64 GB ausgelegt. | `slurm/train.sbatch:4-9` | Eigene gpu8-Variante mit `-p gpu8 --gres=gpu:8`, mehr CPUs und Speicher. |
| 4.7 | `NCCL_DEBUG=INFO` wird nur ab zwei Knoten gesetzt. | `slurm/common.sh:24-27` | Auch bei `SLURM_GPUS_ON_NODE > 1` setzen. |
| 4.8 | `check.sbatch` benchmarkt nur eine GPU und misst keine All-reduce-Bandbreite. | `slurm/check.sbatch:34-36` | Auf gpu8 einen eigenen 650-MB-All-reduce-Test laufen lassen (Abschnitt 5). |
| 4.9 | Instruct-Batches haben variable Längen; `torch.compile` kompiliert neu. | `instruct.py:84-105, 108-139` | Auf feste Länge padden oder bucketen; für den Test `compile_backend = "none"`. |
| 4.10 | `InstructSplits` wird auf jedem Rang neu aus Parquet gebaut und tokenisiert. | `scripts/train_instruct.py:89-98` | Einmal tokenisieren und als Shard/`.pt` teilen, oder Rang 0 baut und die anderen laden. |
| 4.11 | `collate_instruct` padet pro Batch; `targets.numel()` zählt auch Padding als Tokens. | `instruct.py:84-105`, `loop.py:206` | Für Instruct die gültigen Tokens (`targets != -100`) zählen oder beide Werte berichten. |
| 4.12 | `evaluate` macht pro Batch mehrere `.item()`-Synchronisationen. | `loop.py:44-51` | Loss und Tokenzahl auf der GPU sammeln, einmal synchronisieren. |
| 4.13 | Jeder neue Bestwert schreibt 650 MB Checkpoint auf Rang 0; die anderen Ränge warten am nächsten All-reduce. | `loop.py:148-156`, `train.py:259-263` | Nur am Epochenende oder seltener speichern; Schreiben asynchron. |
| 4.14 | Nicht-Rang-0 initialisiert W&B trotzdem im Modus `disabled`. | `train.py:246-258` | Auf den anderen Rängen `wandb.init` ganz überspringen. |
| 4.15 | `scaling_table` gruppiert nur nach `world_size`. Ein 8-Knoten-Lauf und ein 1-Knoten-Lauf mit 8 GPUs kollidieren. | `src/infm_sota2/results.py:52-78, 132-143` | Knotenzahl, GPU-Modell oder Topologie in den Schlüssel aufnehmen. |
| 4.16 | `label` ist `...-gpus8` in beiden Topologien; W&B-Namen kollidieren. | `train.py:94` | Knotenzahl/GPU in `label` oder `group` aufnehmen. |
| 4.17 | Der Speedup in `scaling_table` ist relativ zu **einer** GPU, nicht zu einer Topologie. | `results.py:52-78` | Für den gpu8-Vergleich eine eigene Auswertung mit 1-GPU-Baseline auf derselben Hardware. |
| 4.18 | `_mfu` schätzt die Spitzenleistung nur über den GPU-Namen; MIG/andere Varianten werden nicht erkannt. | `train.py:348-362`, `benchmark.py:52-60, 112-120` | Bei MIG die Peak-Leistung anpassen oder MFU als `None` melden. |
| 4.19 | `cuda:local_rank` setzt voraus, dass `CUDA_VISIBLE_DEVICES` alle GPUs des Jobs enthält. | `src/infm_sota2/env.py:41-46` | Vor `torchrun` prüfen, dass genau 8 GPUs sichtbar sind. |
| 4.20 | `batch_size % world_size` wird geprüft, aber lokale Batch 1 wird nicht gewarnt. | `train.py:214-222` | Warnung bei `batch_size // world_size < 4` ausgeben. |
| 4.21 | `DataLoader` ohne `pin_memory`, `non_blocking` und Prefetch. | `data.py:280-285`, `instruct.py:201-207`, `loop.py:185-186` | `pin_memory=True` und `non_blocking=True`; Worker nur bei teurem `__getitem__`. |
| 4.22 | `eval_every` zählt Schritte, nicht Epochen. Bei größerer Batch gibt es viel weniger Validierungspunkte. | `configs/lotr-small-main.toml:37`, `configs/lotr-small-scaling.toml:40` | Bei Batch 128 `eval_every` an die Schrittzahl anpassen. |
| 4.23 | `DropLast` des `DistributedSampler` kann bei kleinem Datensatz und vielen Rängen 0 Batches pro Rang ergeben. | `data.py:272-279`, `loop.py:110-112` | Datensatzgröße gegen `world_size * local_batch` prüfen. |

---

## 5. Konkreter Diagnose-Plan

1. **JSON lesen.** Pfad:
   `results/week06/<user>/<group>/<label>-job<id>.json`.
   Notieren: `environment.world_size`, `environment.gpu`,
   `config.train.batch_size`, `config.model_class`,
   `config.train.precision`, `config.train.compile_backend`,
   `result.tokens_per_second`, `result.tokens_seen`, `fit_seconds`, `mfu`,
   `peak_memory_gb`.
   Danach `result.tokens_seen / fit_seconds` ausrechnen und mit
   `result.tokens_per_second` vergleichen.

2. **GPU- und Prozesszahl prüfen.** Im Log die Zeile `Rang x von y` suchen.
   `scontrol show job <id>` und
   `sacct -j <id> --format=JobID,Nodelist,AllocTRES,MaxRSS,Elapsed`.
   `nvidia-smi -L` (MIG?) und `nvidia-smi topo -m` (NVLink?).

3. **NCCL sichtbar machen.** `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET`
   setzen und den Lauf wiederholen. Im Log nach `via P2P`, `SHM`, `NVLS`,
   `Channel` und `Socket` suchen. `Socket` oder fehlendes `NVLS`/`P2P` ist ein
   Warnsignal.

4. **All-reduce isoliert messen.** Auf gpu8 mit 8 Rängen einen 650-MB-Tensor
   (163 Mio. fp32) 20-mal all-reduzieren und die Zeit pro Aufruf loggen.
   Erwartung auf NVLink: wenige Millisekunden. Sind es >50 ms, ist die
   Kommunikation das Problem, nicht das Modell. Beispiel (nur zur Diagnose,
   nicht im Repo):

   ```python
   # /tmp/allreduce_bench.py, Aufruf:
   # torchrun --nproc-per-node=8 /tmp/allreduce_bench.py
   import os, time, torch, torch.distributed as dist
   dist.init_process_group("nccl")
   torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
   x = torch.ones(163_000_000 // 2, device="cuda")  # ~326 MB Nutzdaten
   for _ in range(3):
       dist.all_reduce(x)
   torch.cuda.synchronize()
   start = time.perf_counter()
   for _ in range(20):
       dist.all_reduce(x)
   torch.cuda.synchronize()
   if dist.get_rank() == 0:
       print((time.perf_counter() - start) / 20 * 1000, "ms/all_reduce")
   dist.destroy_process_group()
   ```

5. **Batch-Serie messen.** Auf gpu8 dieselbe Konfiguration mit globaler Batch
   8, 32 und 128 laufen lassen (lokale Batch 1, 4, 16). Wenn nur Batch 8
   langsam ist, ist es die Kommunikation/Launch-Overhead; wenn alle ähnlich
   langsam sind, ist es NCCL, Compile oder die Umgebung.

6. **Instruct getrennt testen.** Falls der 12k-Lauf Instruction-Tuning war:
   einmal mit `compile_backend = "none"` und einmal mit fester Padding-Länge
   laufen lassen. Der Unterschied zeigt, ob die Recompiles schuld sind.

---

## 6. Fazit

- **Konkrete Ursache für `puzifsq5`:** GPU 7 auf `gpu801` war thermisch gedrosselt
  (345–675 MHz bei 86–89 °C statt 1980 MHz bei 38–68 °C). In synchronem DDP ist
  damit die langsamste GPU der Takt des ganzen Jobs; die übrigen sieben waren zu
  ca. 80 % im Leerlauf. Das ist der belegte Hauptgrund. Siehe Abschnitt 0.
- 12.000 Tokens/s sind für 8x H100 SXM5 kein plausibles Ergebnis für
  GPT-2 Small mit 256 Tokens. Bei diesem Lauf war die Zahl echter
  Trainingsdurchsatz, keine Wanduhr-Verzerrung.
- Der DataLoader mit `num_workers=0` ist bei den im Speicher liegenden
  Token-Tensoren nicht die Ursache.
- Die erste Prüfung ist immer: `result.tokens_per_second` gegen
  `tokens_seen / fit_seconds`, `environment.world_size` gegen die erwarteten 8
  und die GPU-Temperaturen/-Takten (`nvidia-smi -q -d CLOCK,TEMPERATURE,POWER`)
  prüfen.
- Für belastbare Skalierungsaussagen: gleiche globale Batch, gleiche
  Lernrate, mindestens 2 Epochen, 1-GPU-Baseline auf derselben Hardware,
  und getrennte Angabe von steady-state Tokens/s und Wanduhr.
