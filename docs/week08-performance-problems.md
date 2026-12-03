# gpu8-Testlauf: nur 12.000 Tokens/s – Ursache

**Stand:** 2026-12-03 · Branch `docs/week08-performance-problems` auf Basis von
`week/08`.
**Anlass:** Testlauf auf `gpu8` (8× H100 SXM5, NVLink) erreichte nur
**12.701 Tokens/s**.
**Ergebnis:** Ursache ist **thermisches Throttling von GPU 7** auf `gpu801`.
Synchones DDP wartet auf die langsamste GPU, daher lief der ganze Job im Takt
dieser einen gedrosselten GPU. **Es ist kein Codefehler und keine
Fehlkonfiguration des Trainings.**

Dieses Dokument hält nur fest, was die Logs zeigten und welche Änderungen nötig
sind – und welche nicht.

---

## 1. Der Lauf

| Feld | Wert |
|---|---|
| W&B-Run | `/hochschule-offenburg/SOTA_2/runs/puzifsq5` |
| Host / Partition | `gpu801`, `gpu8`, 8× `NVIDIA H100 80GB HBM3` |
| Kommando | `-m infm_sota2.cluster.train --config configs/custom-small.toml --resume checkpoints/runs/custom-small-gpus2.pth` |
| Git-Commit | `c705a33` (Branch `new/artur`), **nicht** `week/08` |
| Modell / Daten | GPT-2 Small, `seq_len=256`, `train-*.parquet` (Pre-Training, kein Instruct) |
| Präzision / Compile | `bf16-mixed`, `inductor`, fused AdamW |
| Batch | global 128, **lokal 16**, `world_size=8`, `eval_every=100` |
| Laufzeit | 4831 s, 1500 Schritte, 49,15 Mio. Tokens, `epoch=0.527` |
| Gemessen | `throughput/tokens_per_second = 12701.67` |
| Slurm | `cpus_per_task=8`, `job_cpus_per_node=8`, `mem_per_node=67584` MB, `ntasks_per_node=1` |

**Wichtig:** `12701.67` ist bereits der um `world_size` korrigierte
**Steady-State**-Durchsatz. Das erste Intervall (`torch.compile`) und alle
Validierungen sind im Code ausgeschlossen. Bei 4096 Tokens pro lokaler Batch
ergibt das **~2,58 s pro Trainingsschritt**.

---

## 2. Was die Logs zeigten

`output.log` fehlt im W&B-Run (404). Auswertbar waren Config, Summary und
`run.history(stream="system")` mit 243 GPU-Messpunkten.

| GPU | Ø smClock | Ø Temperatur | Ø Leistung | Ø `smActive` | Ø `pipeTensorActive` |
|---:|---:|---:|---:|---:|---:|
| 0–6 | ~1960 MHz | 38–68 °C | ~260 W | ~29 % | ~0,28 % |
| **7** | **345–675 MHz** (Median 375) | **86–89 °C** | 198 W | **91 %** | **1,5 %** |

- GPU 7 lief über den ganzen Lauf bei **345–675 MHz** statt 1980 MHz und
  dauerhaft bei **86–89 °C**. Das ist thermisches Throttling.
- Die GPUs 0–6 lagen bei 1980 MHz und 38–68 °C – also gesund.
- In **198 von 243** Messpunkten waren die GPUs 0–6 im Leerlauf
  (~150 W, `smActive` ~11 %, `pipeTensorActive` 0,15 %), während GPU 7 weiter
  rechnete (`smActive` 89 %, `pipeFp32Active` 64 %). Die sieben gesunden GPUs
  warteten also auf die eine gedrosselte.
- GPU-Speicher: ~23 GB pro Rang.

### Was dadurch widerlegt ist

- **Keine Wanduhr-Verzerrung.** Die 12.701 Tokens/s sind echter
  Trainingsdurchsatz ohne Compile/Validierung.
- **Keine lokale Batch 1.** Global 128 / 8 Ränge = lokal 16.
- **Keine Instruct-Recompiles.** Es war Pre-Training mit fester `seq_len`.
- **Kein DataLoader-Engpass.** Die Daten liegen vortokenisiert im Speicher.

---

## 3. Warum das den ganzen Job bremst

DDP all-reduced und synchronisiert nach jedem Optimizer-Schritt. Jeder Schritt
kann deshalb nur so schnell sein wie die langsamste GPU. GPU 7 mit ~19–25 % des
Normal-Takts bestimmt damit den Takt aller acht Ränge; die übrigen sieben GPUs
stehen den Großteil der Zeit still. Das erklärt sowohl den niedrigen Durchsatz
als auch die hohe Idle-Zeit und den niedrigen Stromverbrauch der GPUs 0–6.

---

## 4. Welche Änderungen nötig sind

### Notwendig (kein Code)

1. **Knoten `gpu801` meiden bzw. GPU 7 ausschließen**, z. B. mit
   `--exclude=gpu801`, oder den Admin auf die dauerhaft 87 °C heiße GPU 7
   hinweisen.
2. **Vor jedem Lauf prüfen:**
   `nvidia-smi -q -d CLOCK,TEMPERATURE,POWER` und `nvidia-smi topo -m`.
3. **Lauf auf gesundem Knoten wiederholen** und
   `throughput/tokens_per_second` mit 12.701 vergleichen.

### Nicht nötig für diese Ursache

- DataLoader/`num_workers` ändern (Daten sind im Speicher).
- Batchgröße oder Lernrate ändern (lokal 16 war korrekt).
- NCCL/`torch.compile`/Threading debuggen – die Kommunikation war nicht das
  Problem und NVLink-Traffic ist messbar vorhanden.
- Modell, Präzision oder Compile-Backend ändern.

### Optional, erst nach dem GPU-Fix messen

- Mehr Ressourcen für 8 Ränge: `--cpus-per-task=64+`, `--mem=0`;
  `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
- `batch_loss` castet mit `logits.flatten(0, 1).float()` jeden Schritt eine
  zusätzliche FP32-Kopie der Logits (~823 MB). `F.cross_entropy` akzeptiert die
  bf16-Logits direkt – das ist eine mögliche, aber nicht ursächliche Optimierung.
- Validierung läuft auf allen Rängen; nur Rang 0 oder verteilt wäre schneller.
  Betrifft die Wanduhr, nicht den gemessenen Trainingsdurchsatz.

---

## 5. Fazit

Die 12.000 Tokens/s sind **kein Softwareproblem**, sondern Folge einer
thermisch gedrosselten GPU 7 auf `gpu801`. Der Code hat den Job korrekt
ausgeführt; die Hardware konnte nicht mehr liefern. Nach dem Wechsel auf einen
gesunden Knoten sollte derselbe Lauf den erwarteten Durchsatz zeigen, ohne dass
am Code etwas geändert werden muss.
