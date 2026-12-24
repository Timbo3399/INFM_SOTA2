# Hauptlauf auf DACHS: Kurzanleitung

Einzelheiten und Fehlertabellen stehen in [hauptlauf.md](hauptlauf.md) und [dachs.md](dachs.md).

## 1. Einmal einrichten

Konto und VPN wie in [dachs.md](dachs.md), einloggen mit `ssh of_<HSO-Kürzel>@dachs-login.hs-esslingen.de`. Zugriff auf den Workspace und seinen Pfad gibt dir die Person, die ihn angelegt hat ([Abschnitt 1](hauptlauf.md#1-workspace-einrichten)).

```bash
git clone https://github.com/Timbo3399/INFM_SOTA2.git && cd INFM_SOTA2
git switch feature/hauptlauf-implementation   # solange der Hauptlauf nicht in main ist
bash slurm/setup.sh && .venv/bin/wandb login --verify
```

Diese Zeilen ans Ende der `~/.bashrc`, danach `source ~/.bashrc`:

```bash
export SOTA2_DATA_DIR=<Pfad>/data
export SOTA2_CHECKPOINT_DIR=<Pfad>/checkpoints
export SOTA2_MAIL=<eigene Mail-Adresse>
export WANDB_MODE=offline
```

## 2. Starten oder weitermachen

Nur wenn `squeue --name=sota2-pretrain` nichts zeigt, denn es darf nur eine Kette laufen. Kurz in der Gruppe Bescheid sagen, dann:

```bash
cd ~/INFM_SOTA2 && git pull && bash slurm/setup.sh
sbatch --partition=gpu1 --nodes=8 --gres=gpu:1 --cpus-per-task=16 --mem=64G --mail-user="$SOTA2_MAIL" \
  slurm/pretrain.sbatch --config configs/hauptlauf.toml --micro-batch-size 4
```

Derselbe Befehl startet den Lauf oder macht beim letzten Stand weiter. Nach 72 Stunden schickt der Job den nächsten selbst ab. Mit 40 Mrd. Tokens dauert der Lauf rund 88 Stunden, verlängert entsprechend länger.

## 3. In W&B mitschauen

Steht im Log `logs/sota2-pretrain-<Job-ID>.out` die Zeile `Neuer Lauf, …` oder `Fortgesetzt bei Schritt …`, startet die Person, die abgeschickt hat, **genau einmal pro Job**:

```bash
cd ~/INFM_SOTA2 && run=$(ls -td wandb/offline-run-* | head -n 1) && echo "$run"
nohup env WANDB_MODE=online .venv/bin/wandb beta sync --live --yes "$run" > logs/wandb-live.log 2>&1 &
```

Dann zeigt W&B den Run im Projekt `SOTA_2`, Gruppe `hauptlauf`. Kurze Einbrüche der GPU-Auslastung sind normal.

Für alle späteren Jobs auf einmal, auch die Nachfolger und das Instruct-Tuning, einmal starten und dann den Block oben nicht mehr nehmen ([Abschnitt 3](hauptlauf.md#3-wb-beobachten-und-reagieren)):

```bash
cd ~/INFM_SOTA2 && setsid nohup bash slurm/wandb-live.sh > logs/wandb-live.log 2>&1 < /dev/null &
```

## 4. Zweimal am Tag nachsehen

```bash
squeue --name=sota2-pretrain                 # R: läuft, PD: wartet
ls -l "$SOTA2_CHECKPOINT_DIR/hauptlauf/"     # last.pt wird alle 30 Minuten neu geschrieben
grep -h '^Schritt' ~/INFM_SOTA2/logs/sota2-pretrain-*.out | tail -n 1   # Loss und Restzeit
```

- **`last.pt` ist über eine Stunde alt, der Job läuft aber:** Er hängt. Die Person, die abgeschickt hat, löscht ihn mit `scancel <Job-ID>` und macht Schritt 2.
- **`squeue` zeigt nichts, aber weder `DONE` noch `STOP` liegt da:** Der Job ist abgestürzt. Jede Person kann Schritt 2 wiederholen.
- **Anhalten:** `touch "$SOTA2_CHECKPOINT_DIR/hauptlauf/STOP"`. Weiter geht es mit `rm` derselben Datei und Schritt 2.
- **Verlängern:** nur bevor der Abfall der Lernrate beginnt, mit `scripts/raise_budget.py`, siehe [2.8](hauptlauf.md#28-verlängern).

## 5. Nach dem Pre-Training

Liegt `DONE` in `$SOTA2_CHECKPOINT_DIR/hauptlauf/`, ist das Pre-Training fertig. Dann `last.pt` (12 GB) auf den eigenen Rechner holen, in der PowerShell mit `scp of_<HSO-Kürzel>@dachs-login.hs-esslingen.de:<Pfad>/checkpoints/hauptlauf/last.pt .`, und das Instruct-Tuning starten. Es dauert rund 5 Stunden:

```bash
.venv/bin/hf download HuggingFaceTB/smol-smoltalk --repo-type dataset --include "data/*" --local-dir "$SOTA2_DATA_DIR/smol-smoltalk"
uv pip install --python .venv/bin/python pyarrow
sbatch --nodes=8 --mem=64G --time=24:00:00 slurm/train_instruct.sbatch \
  --config configs/instruct-hauptlauf.toml --init "$SOTA2_CHECKPOINT_DIR/hauptlauf/last.pt"
```

Das Instruct-Tuning kann auch schon vorher in die Warteschlange, mit `SOTA2_WAIT_FOR_DONE=1`. Es startet dann von selbst nach `DONE`, siehe [Zu 2.9](hauptlauf.md#zu-29-nach-dem-hauptlauf).
