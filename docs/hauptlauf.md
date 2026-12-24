# Hauptlauf auf dem bwUniCluster

Diese Anleitung führt durch den Hauptlauf aus Woche 10: Workspace einrichten, Lauf starten, Lauf beobachten. Warum alles so gebaut ist, steht im [Entwurf](plans/2026-12-19-hauptlauf-design.md). Läuft der Hauptlauf auf DACHS, weil der bwUniCluster länger nicht geht, gilt zusätzlich [Abschnitt 4](#4-auf-dachs).

Grundregel für die Gruppe: Wer zuerst kann, macht den nächsten Schritt. Vor dem Starten oder Anhalten des Hauptlaufs sagt man kurz in der Gruppe Bescheid. Es darf immer nur eine Kette laufen.

## 0. Einmal pro Person: Konto, Login, Klon

1. In bwIDM (<https://login.bwidm.de>) den Dienst bwUniCluster 3.0 registrieren, die Zwei-Faktor-Anmeldung mit einer OTP-App einrichten und ein Service-Passwort setzen. Das geht wie bei DACHS, siehe [dachs.md](dachs.md).
2. Außerhalb der Hochschule das VPN der HS Offenburg verbinden, ohne Split-Tunneling. Der Cluster nimmt nur Verbindungen aus dem BelWü-Netz an.
3. Einloggen:

   ```bash
   ssh of_<HSO-Kürzel>@uc3.scc.kit.edu
   ```

   Beim ersten Mal nur `yes` eingeben, wenn der Fingerabdruck genau so aussieht:

   ```text
   ED25519 key fingerprint is SHA256:5mZYEpKigwK5ibBMHRrh3WIkOtCqomJW6H7OMbPk3ec
   ```

   Danach fragt der Server nach dem OTP-Code und dann nach dem Service-Passwort. Klappt der Benutzername nicht, steht das richtige Präfix im [Wiki](https://wiki.bwhpc.de/e/BwUniCluster3.0/Login).
4. Repo klonen und einrichten:

   ```bash
   git clone https://github.com/Timbo3399/INFM_SOTA2.git
   cd INFM_SOTA2
   bash slurm/setup.sh
   ```

   Solange der Code für den Hauptlauf noch nicht in `main` ist, vor `setup.sh` noch `git switch feature/hauptlauf-implementation`.

5. Bei W&B anmelden, mit dem API-Key von <https://wandb.ai/authorize>:

   ```bash
   .venv/bin/wandb login --verify
   ```

   Kommt `API key verification failed`, war der Key nicht richtig eingefügt. Er steht dann trotzdem in `~/.netrc`, und ein zweites `wandb login` hält ihn für gültig. Deshalb mit `--relogin` noch einmal: `.venv/bin/wandb login --relogin --verify`.

6. Den Prüf-Job abschicken. Er zeigt, ob die Rechenknoten ins Internet kommen:

   ```bash
   sbatch --partition=gpu_h100 slurm/check.sbatch
   ```

   Das Ergebnis steht in `logs/sota2-check-<Job-ID>.out`. Steht dort in der Zeile `internet` ein `api.wandb.ai nein`, kommen die Rechenknoten nicht ins Internet. Dann kommt `export WANDB_MODE=offline` in die `~/.bashrc`, und es gilt der Offline-Fall in Abschnitt 3.

## 1. Workspace einrichten

Das macht eine Person, die zuerst kann, einmal für alle. Nur diese Person kann den Workspace später verlängern.

1. Workspace für 60 Tage anlegen und den Pfad merken:

   ```bash
   ws_allocate sota2 60
   WS=$(ws_find sota2)
   echo "$WS"
   ```

2. Die Ordner für Daten und Checkpoints anlegen:

   ```bash
   mkdir -p "$WS/data" "$WS/checkpoints"
   ```

3. Allen Lese- und Schreibrechte geben, einmal pro Person aus der Gruppe, **auch für dich selbst**:

   ```bash
   setfacl -R -m u:of_<Kürzel>:rwX,d:u:of_<Kürzel>:rwX "$WS"
   ```

   Das `d:` sorgt dafür, dass die Rechte auch für alle Dateien gelten, die später dazukommen. Der Eintrag für dich selbst ist nötig, weil Dateien, die andere anlegen, ihnen gehören. Ohne ihn könntest du zum Beispiel ihr `last.pt` nicht überschreiben.
4. Prüfen: `getfacl "$WS"` zeigt für jede Person eine Zeile `user:of_<Kürzel>:rwx` und eine Zeile `default:user:of_<Kürzel>:rwx`.
5. Den Pfad aus Schritt 1 in die Gruppe schicken.

Danach macht **jede Person**, auch die mit dem Workspace:

6. Diese drei Zeilen ans Ende der `~/.bashrc` schreiben, mit dem Pfad aus der Gruppe und der eigenen Mail-Adresse:

   ```bash
   export SOTA2_DATA_DIR=<Pfad>/data
   export SOTA2_CHECKPOINT_DIR=<Pfad>/checkpoints
   export SOTA2_MAIL=<eigene Mail-Adresse>
   ```

   Danach `source ~/.bashrc`.
7. Prüfen, ob Schreiben klappt:

   ```bash
   touch "$SOTA2_CHECKPOINT_DIR/test-$USER" && rm "$SOTA2_CHECKPOINT_DIR/test-$USER" && echo ok
   ```

   Kommt `Permission denied`, wiederholt die Person mit dem Workspace Schritt 3 für dich.

**Verlängern:** Ab 7 Tagen vor dem Ablauf kommt jeden Tag eine Mail. Dann verlängert die Person mit dem Workspace um weitere 60 Tage, das geht dreimal:

```bash
ws_extend sota2 60
```

**Aus Versehen abgelaufen:** Ein abgelaufener Workspace bleibt 30 Tage erhalten. `ws_restore -l` zeigt ihn, das [Wiki](https://wiki.bwhpc.de/e/Workspace) erklärt das Zurückholen.

## 2. Hauptlauf starten

Wer startet, sagt vorher in der Gruppe Bescheid. Alle Befehle laufen im eigenen Klon.

### 2.1 Code aktualisieren

```bash
cd ~/INFM_SOTA2
git pull
bash slurm/setup.sh
```

### 2.2 Daten laden

Das passiert einmal für alle, auf dem Login-Knoten. Trainiert wird auf FineWeb-Edu und DCLM im Verhältnis 60 zu 40, warum, steht im [Entwurf](plans/2026-12-19-hauptlauf-design.md#2-daten). Die 40 Trainingsdateien aus FineWeb-Edu sind 86 GB groß, die 20 aus DCLM 56 GB. Dazu kommt eine Datei aus FineWeb-Edu für die Validierung:

```bash
.venv/bin/hf download HuggingFaceFW/fineweb-edu --repo-type dataset \
  --include "sample/100BT/00[0-3]_*.parquet" --local-dir "$SOTA2_DATA_DIR/fineweb-edu"
.venv/bin/hf download HuggingFaceFW/fineweb-edu --repo-type dataset \
  --include "sample/100BT/013_00009.parquet" --local-dir "$SOTA2_DATA_DIR/fineweb-edu"
.venv/bin/hf download HuggingFaceFW/dclm_100BT-shuffled --repo-type dataset \
  --include "data/train-000[01]?-of-00100.parquet" --local-dir "$SOTA2_DATA_DIR/dclm"
```

Bricht die Verbindung ab, denselben Befehl noch einmal ausführen. Fertige Dateien werden übersprungen. Prüfen: `ls "$SOTA2_DATA_DIR/fineweb-edu/sample/100BT" | wc -l` zeigt `41`, `ls "$SOTA2_DATA_DIR/dclm/data" | wc -l` zeigt `20`. `du -sh --apparent-size "$SOTA2_DATA_DIR/fineweb-edu" "$SOTA2_DATA_DIR/dclm"` zeigt rund `81G` und `53G`, denn `du` rechnet in GiB.

### 2.3 Tokenisieren

Auch das passiert einmal für alle, als CPU-Job. Auf DACHS dauerte es mit 48 Kernen 15 Minuten. Ein Job tokenisiert beide Quellen in denselben Ordner:

```bash
sbatch slurm/prepare-tokens.sbatch \
  --train "$SOTA2_DATA_DIR/fineweb-edu/sample/100BT/00[0-3]_*.parquet" \
          "$SOTA2_DATA_DIR/dclm/data/train-000[01]?-of-00100.parquet" \
  --val "$SOTA2_DATA_DIR/fineweb-edu/sample/100BT/013_00009.parquet" \
  --out "$SOTA2_DATA_DIR/tokens/hauptlauf"
```

- `squeue -u $USER` zeigt den Job, `logs/sota2-prepare-<Job-ID>.out` den Fortschritt.
- Fertig ist es, wenn `ls "$SOTA2_DATA_DIR/tokens/hauptlauf"` 61 Dateien mit der Endung `.bin` zeigt: 40 aus FineWeb-Edu, 20 aus DCLM (`train-…`) und `val.bin`. `du -sh --apparent-size "$SOTA2_DATA_DIR/tokens/hauptlauf"` zeigt `96G`, das sind rund 100 GB. Am Ende des Logs steht `FineWeb-Edu 30.1 Mrd., DCLM 21.0 Mrd. Tokens, DCLM-Anteil 41 %`, zusammen also 51 Mrd. Tokens.
- Bricht der Job ab, schickt man ihn einfach noch einmal ab. Fertige Dateien werden übersprungen.
- Erst danach den Hauptlauf starten. Der erste Start mischt alle Dateien, die dann im Ordner liegen. DCLM-Dateien, die erst später dazukommen, kämen erst ganz am Ende dran statt gemischt.

Bestehende Token-Dateien müssen unverändert bleiben. Für ein größeres Budget kann man während einer Pause weitere Trainingsdateien hinzufügen, aus beiden Quellen im Verhältnis 60 zu 40. Beim Fortsetzen mischt das Training deren Fenster separat und hängt sie an die bisherige Reihenfolge an. Ohne neue Dateien geht es mit einem zweiten Durchgang durch dieselben, siehe 2.8.

### 2.4 Kette testen

Ein Mini-Lauf aus zwei Jobs von je 15 Minuten prüft, ob die Kette pausiert, von selbst weitermacht und auf `STOP` hört:

```bash
SOTA2_STOP_MINUTES=5 sbatch --nodes=1 --gres=gpu:1 --cpus-per-task=24 --time=00:15:00 \
  --mail-user="$SOTA2_MAIL" slurm/pretrain.sbatch --config configs/smoke-pretrain.toml
```

1. Job 1 läuft rund 10 Minuten. Dann steht im Log `Pausiert (Frist)`.
2. `squeue -u $USER` zeigt danach Job 2, erst wartend, dann laufend.
3. Im Log von Job 2 steht `Fortgesetzt bei Schritt …`. Jetzt `touch "$SOTA2_CHECKPOINT_DIR/smoke-pretrain/STOP"`.
4. Job 2 endet kurz danach mit `Angehalten (STOP)`. `squeue -u $USER` zeigt keinen Job 3.
5. Aufräumen: `rm -r "$SOTA2_CHECKPOINT_DIR/smoke-pretrain"`.

Kommt kein Job 2, darf ein Job auf dem Cluster keinen anderen abschicken. Dann geht der Hauptlauf trotzdem: Nach jedem 72-Stunden-Job schickt jemand denselben `sbatch`-Befehl noch einmal ab.

### 2.5 Hauptlauf abschicken

```bash
sbatch --nodes=2 --mail-user="$SOTA2_MAIL" slurm/pretrain.sbatch --config configs/hauptlauf.toml
```

1. `squeue -u $USER` zeigt den Job, erst mit `PD` (wartet), dann mit `R` (läuft). `squeue --start -j <Job-ID>` schätzt, wann er startet. Läuft er schon, zeigt `--start` ihn nicht mehr.
2. Im Log `logs/sota2-pretrain-<Job-ID>.out` stehen ganz oben die GPUs, die Accumulation, das Budget und der Link zum W&B-Run. Ansehen mit `tail -n 30 logs/sota2-pretrain-<Job-ID>.out`.
3. In der ersten Stunde W&B prüfen, wie in Abschnitt 3 beschrieben.
4. Bricht der Job in den ersten Minuten mit `OutOfMemoryError` ab, denselben Befehl mit `--micro-batch-size 4` am Ende noch einmal abschicken.

Ab jetzt läuft die Kette allein. Geschätzt braucht der Lauf mit 2 Knoten rund 28 Stunden, also wahrscheinlich nur einen Job. Dauert es länger als 72 Stunden, startet der nächste Job von selbst und macht beim letzten Stand weiter.

**Auf DACHS** sieht der Befehl anders aus, siehe [Abschnitt 4](#4-auf-dachs).

### 2.6 Anhalten und fortsetzen

Jede Person aus der Gruppe kann das, nicht nur die Person, die gestartet hat. Einen Job löschen (`scancel`) kann allerdings nur die Person, die ihn abgeschickt hat.

- **Anhalten:** `touch "$SOTA2_CHECKPOINT_DIR/hauptlauf/STOP"`, dann mit `squeue --name=sota2-pretrain` nachsehen, was der Job gerade macht:
  - **Er läuft (`R`):** Er sichert nach dem laufenden Schritt und endet. Es kommt kein Nachfolger. Warten, bis in W&B unter „Logs“ `Angehalten (STOP)` steht. Das sieht man auch, wenn man den Job nicht selbst gestartet hat.
  - **Er wartet (`PD`):** Gerade rechnet kein Job, deshalb kommt die Zeile in W&B nicht. `STOP` liegen lassen, bis er gestartet ist und sofort wieder endet. Schneller geht es, wenn die Person, die abgeschickt hat, ihn mit `scancel <Job-ID>` löscht.

  Angehalten ist der Lauf erst, wenn `squeue --name=sota2-pretrain` leer ist.
- **Fortsetzen:** erst, wenn `squeue --name=sota2-pretrain` leer ist, sonst rechnen zwei Ketten am selben `last.pt`. Dann `rm "$SOTA2_CHECKPOINT_DIR/hauptlauf/STOP"` und den Befehl aus 2.5 abschicken. Der Lauf macht beim letzten Stand weiter, im selben W&B-Run.

### 2.7 Früher beenden

Das ist nötig, wenn absehbar ist, dass die Cluster-Zeit nicht reicht. Ein Grund wäre eine Restzeit im Log, die länger ist als die Zeit, die wir noch haben. Der Lauf bekommt dann ein kleineres Budget und beginnt sofort mit dem Abfall der Lernrate. Das gilt, solange das neue Budget höchstens das 1,25-Fache der gesehenen Tokens ist. Darüber beginnt der Abfall bei 80 % des neuen Budgets. Hat der Abfall einmal begonnen, lässt sich das Budget nur noch senken, nicht mehr erhöhen.

1. Anhalten wie in 2.6 und warten, bis `squeue --name=sota2-pretrain` leer ist.
2. In W&B oder im Log nachsehen, wie viele Tokens schon gesehen sind (`tokens_seen`).
3. Das neue Budget ist mindestens diese Zahl mal 1,2. Bei 20 Mrd. gesehenen Tokens sind das 24 Mrd., der Abfall dauert dann rund 4 Mrd. Tokens. Bleibt mehr Zeit, darf das Budget größer sein. Wie viele Tokens pro Stunde gehen, ist `throughput/tokens_per_second` mal 3600, mit 2 Knoten geschätzt rund 1,4 Mrd.
4. `STOP` löschen und so abschicken:

   ```bash
   sbatch --nodes=2 --mail-user="$SOTA2_MAIL" slurm/pretrain.sbatch \
     --config configs/hauptlauf.toml --tokens 24_000_000_000
   ```

Das Training verwendet nur vollständige globale Batches. Das neue Budget steht gleich nach dem Start in `last.pt`. Spätere Jobs brauchen `--tokens` nicht mehr.

### 2.8 Verlängern

Bleibt mehr Cluster-Zeit als gedacht, darf das Budget wachsen. Das geht nur, bis der Abfall der Lernrate beginnt, also bis 80 % des bisherigen Budgets. Danach lässt es sich nur noch senken.

Die Token-Dateien reichen für 51 Mrd. Tokens. Für mehr gibt es einen zweiten Durchgang: Jede Trainingsdatei kommt als Link `pass2-<Name>` ein zweites Mal in den Ordner. Beim nächsten Start hängt das Training deren Fenster an wie neue Dateien, separat gemischt. Nach dem ersten Durchgang sieht es so jedes Fenster ein zweites Mal, in neuer Reihenfolge. Das schadet kaum: In [Muennighoff et al. 2023](https://arxiv.org/abs/2305.16264) waren bis zu vier Durchgänge fast so gut wie neue Daten. Neue Dateien aus 2.2 und 2.3 gingen auch, müssen aber fertig sein, bevor der Job startet, der sie braucht.

`scripts/raise_budget.py` ändert das Budget direkt in `last.pt`. So behält ein wartender Job seinen Platz in der Warteschlange, den ein neues Abschicken mit `--tokens` wie in 2.7 kostet.

1. Es darf kein Job rechnen: `squeue --name=sota2-pretrain` zeigt `PD` oder nichts. Läuft einer, erst anhalten (2.6). Das Skript prüft das auch, aber nur für die eigenen Jobs.
2. Erst ansehen, was passiert, auf dem Login-Knoten im eigenen Klon:

   ```bash
   .venv/bin/python scripts/raise_budget.py --config configs/hauptlauf.toml \
     --tokens 80_000_000_000 --second-pass --dry-run
   ```

   Es zeigt den Stand, wo der Abfall neu beginnt, wo der Lauf endet und ab welchem Schritt der zweite Durchgang kommt. Die Warnung zu NumPy davor ist harmlos.
3. Denselben Befehl ohne `--dry-run`. Er legt die Links an, schreibt `last.pt` neu, rund 12 GB, und liest das Budget zur Kontrolle zurück. Hat der Abfall schon begonnen oder reichen die Daten nicht, bricht er ab und ändert nichts.
4. Beim nächsten Start steht im Log `Fortgesetzt bei Schritt …, Budget 80000000000 Tokens`.

Ein Instruct-Tuning, das schon mit `--dependency=afterok` hinter dem wartenden Job steht, würde nun mitten im Lauf starten. Es muss weg (`scancel <Job-ID>`) und mit `SOTA2_WAIT_FOR_DONE=1` neu in die Warteschlange (2.9).

### 2.9 Nach dem Hauptlauf

1. In `"$SOTA2_CHECKPOINT_DIR/hauptlauf"` liegt die Datei `DONE`.
2. **Sichern:** Auf dem eigenen Rechner einmal den letzten Stand holen, rund 12 GB mit Modell und Optimizer:

   ```bash
   scp of_<HSO-Kürzel>@uc3.scc.kit.edu:<Pfad>/checkpoints/hauptlauf/last.pt .
   ```

   Das geht auch während des Laufs. Der Job schreibt einen neuen Stand erst nach `last.pt.tmp` und ersetzt `last.pt` dann in einem Schritt, `last.pt` ist also immer vollständig. Nur `last.pt.tmp` nicht kopieren.

3. **Instruct-Tuning:** smol-smoltalk einmal auf dem Login-Knoten laden. Die Dateien sind Parquet, dafür braucht der eigene Klon PyArrow, nach jedem `uv sync` oder `setup.sh` wieder neu. Dann abschicken:

   ```bash
   .venv/bin/hf download HuggingFaceTB/smol-smoltalk --repo-type dataset \
     --include "data/*" --local-dir "$SOTA2_DATA_DIR/smol-smoltalk"
   uv pip install --python .venv/bin/python pyarrow

   sbatch --partition=gpu_h100 --gres=gpu:4 --mem=200G --time=24:00:00 slurm/train_instruct.sbatch \
     --config configs/instruct-hauptlauf.toml --init "$SOTA2_CHECKPOINT_DIR/hauptlauf/last.pt"
   ```

   smol-smoltalk ist die Teilmenge von SmolTalk, die Hugging Face für seine kleinen Modelle nimmt, siehe [Entwurf](plans/2026-12-19-hauptlauf-design.md#6-instruct-tuning-ab-eigenem-checkpoint). Das Skript fordert 64 GB Hauptspeicher an, gedacht für DACHS mit einer GPU pro Knoten. Hier hält jeder der 4 Prozesse ganz smol-smoltalk im Speicher, an einer der vier Dateien gemessen und hochgerechnet rund 22 GB. Deshalb `--mem=200G`, ein Knoten hat 768 GB. Das Instruct-Tuning kann nicht fortsetzen, deshalb die großzügige Zeit.

   **Schon vorher einreihen:** Mit `SOTA2_WAIT_FOR_DONE=1` darf das Instruct-Tuning in die Warteschlange, während das Vortraining noch rechnet oder wartet. `<Job-ID>` ist der Job der Kette, den `squeue --name=sota2-pretrain` zeigt:

   ```bash
   SOTA2_WAIT_FOR_DONE=1 sbatch --dependency=afterok:<Job-ID> --kill-on-invalid-dep=yes \
     --mail-type=END,FAIL --mail-user="$SOTA2_MAIL" \
     --partition=gpu_h100 --gres=gpu:4 --mem=200G --time=24:00:00 slurm/train_instruct.sbatch \
     --config configs/instruct-hauptlauf.toml --init "$SOTA2_CHECKPOINT_DIR/hauptlauf/last.pt"
   ```

   - Liegt beim Start noch kein `DONE` neben `last.pt`, reiht sich der Job hinter den nächsten Job der Kette ein, mit denselben Ressourcen und Mails, und endet nach Sekunden. Im Log steht dann `Noch kein DONE: Das Instruct-Tuning wartet jetzt auf Job …`, und mit `END` kommt eine kurze Mail. Die Mail nach Stunden ist das fertige Instruct-Tuning.
   - Stürzt ein Job der Kette ab, löscht Slurm das Instruct-Tuning aus der Warteschlange (`--kill-on-invalid-dep=yes`). Endet die Kette mit `STOP`, endet es mit dem Fehler `Die Kette ist abgerissen`. In beiden Fällen nach dem Neustart der Kette neu einreihen.

4. **Sichern:** Das Ergebnis des Instruct-Tunings heißt `instruct-hauptlauf-gpus4.pth`. Es liegt direkt in `$SOTA2_CHECKPOINT_DIR`, nicht in `hauptlauf/`. Auf dem eigenen Rechner holen:

   ```bash
   scp of_<HSO-Kürzel>@uc3.scc.kit.edu:<Pfad>/checkpoints/instruct-hauptlauf-gpus4.pth .
   ```

   Als Chat-API für die Arena ausliefern: [api.md](api.md#starten).

## 3. W&B beobachten und reagieren

Der Run liegt im Projekt [`SOTA_2`](https://wandb.ai/hochschule-offenburg/SOTA_2), Gruppe `hauptlauf`. Unter „Logs“ steht dort auch die Ausgabe des Jobs. So sehen alle, was passiert, nicht nur die Person, die gestartet hat.

**Wie oft:** zweimal am Tag reicht, morgens und abends, je fünf Minuten. Bei einem Absturz kommt eine Mail an die Person, die abgeschickt hat. `squeue` bitte nicht in einer Schleife oder mit `watch` aufrufen, das verbietet der Cluster.

**Ohne Internet auf den Rechenknoten** (`WANDB_MODE=offline`): Der Job schreibt die W&B-Daten nach `wandb/` im Klon der Person, die abgeschickt hat. Der Login-Knoten kommt ins Internet und sieht denselben Ordner. Von dort kann ein Live-Sync die Daten hochladen, während der Job läuft. Den Ordner des Jobs gibt es erst, wenn im Log `Neuer Lauf` oder `Fortgesetzt bei Schritt …` steht, und dann ist er der neueste. Ab da startet die Person den Live-Sync, auf dem Login-Knoten in ihrem Klon:

```bash
run=$(ls -td wandb/offline-run-* 2>/dev/null | head -n 1)
if pgrep -u "$USER" -f "wandb beta sync" > /dev/null; then
  echo "Live-Sync läuft schon, nichts gestartet"
elif [ -n "$run" ]; then
  nohup env WANDB_MODE=online .venv/bin/wandb beta sync --live --yes "$run" > logs/wandb-live.log 2>&1 &
  echo "Live-Sync für $run"
else
  echo "Noch kein W&B-Ordner, der Job hat W&B noch nicht gestartet"
fi
```

- Dann sehen alle die Kurven wie gewohnt in W&B. Ausprobiert am 20.12.2026 im Kettentest: Beide Jobs landeten im selben Run, die Kurven liefen ohne Lücke durch.
- Jeder Job der Kette legt einen eigenen Ordner an. Der Live-Sync muss deshalb für jeden Job neu gestartet werden, und zwar genau einmal. Ein zweiter für denselben Ordner legt die Punkte wahrscheinlich doppelt an. Startet er erst später, holt er alles Bisherige nach.
- Er läuft auf dem Login-Knoten, auf dem er gestartet wurde, und nur dort findet ihn `pgrep`. Ob er noch läuft, zeigen W&B und `ls -l logs/wandb-live.log`. Ob er das Abmelden übersteht, ist nicht ausprobiert.
- Ordner und Log gibt es nur im Klon der Person, die abgeschickt hat. Die Nachfolger der Kette laufen unter ihrem Konto, deshalb startet auch nur sie deren Live-Sync.
- Stürzt der Job ab, kann der Live-Sync hängen bleiben. Dann beendet ihn `pkill -f "wandb beta sync"`.

**Für die ganze Kette auf einmal** startet `slurm/wandb-live.sh` für jeden neuen Ordner in `wandb/` genau einen Live-Sync, auch für die Nachfolger, die die Kette selbst abschickt, und fürs Instruct-Tuning. Einmal auf dem Login-Knoten im eigenen Klon:

```bash
setsid nohup bash slurm/wandb-live.sh > logs/wandb-live.log 2>&1 < /dev/null &
```

- Ordner, die beim ersten Start schon da sind, fasst es nicht an. Für sie gilt der Block oben. Danach den Block oben nicht mehr nehmen, sonst laufen zwei Syncs für denselben Ordner.
- Es schaut alle 10 Minuten nach. `logs/wandb-live.log` zeigt jeden gestarteten Sync, `logs/wandb-live/<Ordner>.log` dessen Ausgabe.
- Ob der Login-Knoten es tagelang laufen lässt, ist nicht ausprobiert. Zeigt `pgrep -u "$USER" -f slurm/wandb-live.sh` nichts mehr, einfach neu starten. Es holt die Ordner nach, die inzwischen dazugekommen sind, und startet für keinen Ordner einen zweiten Sync. Das gilt auch, wenn es auf einem anderen Login-Knoten noch läuft: `pgrep` findet es nur auf dem Knoten, auf dem es gestartet wurde.
- Beenden: `pkill -u "$USER" -f slurm/wandb-live.sh`. Schon gestartete Syncs laufen weiter.

Ohne Live-Sync zeigt W&B erst nach dem Job etwas. Bis dahin steht alles Wichtige im Log `logs/sota2-pretrain-<Job-ID>.out`. Bei jeder Validierung, alle 1000 Schritte, kommt dort eine Zeile mit Schritt, Tokens, Zug- und Validierungs-Loss, Tokens/s und Restzeit. Auf dem bwUniCluster ist das etwa alle 45 Minuten, auf DACHS nur alle zwei bis drei Stunden. Dazwischen zeigt `ls -l "$SOTA2_CHECKPOINT_DIR/hauptlauf/last.pt"`, dass der Job lebt, denn die Datei wird alle 30 Minuten neu geschrieben. Die Person schaut zweimal am Tag hinein und schreibt den Stand in die Gruppe. Nach jedem Job lädt sie dessen Ordner hoch, den neuesten in `wandb/`, auf dem Login-Knoten in ihrem Klon. Ordner, die schon hochgeladen sind, nicht noch einmal:

```bash
WANDB_MODE=online .venv/bin/wandb sync "$(ls -td wandb/offline-run-* | head -n 1)"
```

### So sieht es normal aus

| Kurve | normal |
|---|---|
| `train/loss` | beginnt bei rund 10,8, fällt in den ersten paar hundert Schritten steil, dann langsam weiter. Kleine Zacken, die nach einigen hundert Schritten wieder weg sind, sind normal. |
| `val/loss` | fällt mit dem Zug-Loss. Die Validierung ist nur FineWeb-Edu, das Training zu 40 % DCLM, deshalb kann ein gleichbleibender Abstand zwischen beiden liegen. Im ersten Durchgang kommt jeder Text nur einmal vor, deshalb laufen beide nicht auseinander. Im zweiten Durchgang (2.8) fällt der Zug-Loss etwas schneller, weil das Modell die Fenster schon kennt. |
| `train/lr` | steigt in den ersten 2000 Schritten auf 3e-4, bleibt dann gleich und fällt in den letzten 20 % der Schritte gerade auf 3e-5 |
| `train/grad_norm` | meist unter 1, einzelne Spitzen sind normal. In den ersten paar hundert Schritten liegt die Norm oft über 1, auch das ist normal. |
| `throughput/tokens_per_second` | eine flache Linie; der Wert aus der ersten Stunde ist der Vergleich. Der erste Punkt ist niedrig, weil der Job dann noch kompiliert. Alle 30 Minuten knickt die Linie kurz ein, dann schreibt der Job den Checkpoint. Das kostet 10 bis 20 Sekunden. |
| GPU-Auslastung unter „System“ | meist 100 %, mit kurzen Einbrüchen bis 0 %. W&B misst nur die GPU von Rang 0, etwa alle 15 Sekunden für einen Augenblick. Fällt das in den Austausch der Gradienten am Ende eines Schritts oder in einen Checkpoint, zeigt es einen Einbruch. Entscheidend ist der Durchsatz. |
| Restzeit im Log (`noch ca. … h`) | wird stetig kleiner |

Im Abfall am Ende fällt der Loss noch einmal deutlich. Das ist gewollt.

### Was tun, wenn …

Die Zahlen hier sind Faustregeln.

| Was du siehst | Was es heißt | Was du tust |
|---|---|---|
| Mail „FAILED“ oder der Job ist weg, ohne dass `DONE` oder `STOP` da ist | Der Job ist abgestürzt | Das Ende des Logs ansehen: `tail -n 50 logs/sota2-pretrain-<Job-ID>.out`. Was du dann tust, steht in den nächsten Zeilen. |
| Im Log `OutOfMemoryError` | zu wenig GPU-Speicher | mit `--micro-batch-size 4` neu abschicken (2.5) |
| Im Log `Loss is nan` | das Training ist numerisch entgleist | in der Gruppe melden, die Gruppe entscheidet. Ein Neustart macht beim letzten Stand vor dem Fehler weiter und sieht dieselben Daten noch einmal. Der NaN kommt deshalb wahrscheinlich wieder. |
| Im Log ein Fehler mit `NCCL`, ein Knoten-Fehler oder ein Timeout | Problem mit Hardware oder Netz | einfach neu abschicken (2.5) |
| Im Log ein anderer Fehler | unklar | nicht blind neu abschicken, in der Gruppe melden |
| `train/loss` springt um mehr als 0,5 hoch und kommt nach 1000 Schritten nicht zurück | das Training ist instabil | anhalten (2.6) und in der Gruppe melden |
| `train/grad_norm` steigt über Stunden stetig an | oft der Vorbote eines Loss-Sprungs | beobachten, beim nächsten Blick in der Gruppe ansprechen |
| `val/loss` steigt, während `train/loss` fällt | sollte im ersten Durchgang nie passieren, eher ein Fehler in den Daten. Im zweiten Durchgang (2.8) hieße es, dass das Modell auswendig lernt | anhalten (2.6) und in der Gruppe melden |
| Tokens/s mehr als 20 % unter dem Wert der ersten Stunde, länger als eine Stunde | ein langsamer Knoten oder ein überlastetes Dateisystem | anhalten und fortsetzen (2.6), dann bekommt der Job oft andere Knoten |
| `last.pt` seit über einer Stunde nicht neu geschrieben (`ls -l "$SOTA2_CHECKPOINT_DIR/hauptlauf/last.pt"`), aber `squeue` zeigt den Job als `R` | der Job hängt | Die Person, die abgeschickt hat, löscht ihn mit `scancel <Job-ID>` und schickt neu ab (2.5). Verloren sind höchstens 30 Minuten. |
| Offline: W&B zeigt seit über einer Stunde keinen neuen Punkt, `last.pt` wird aber weiter alle 30 Minuten geschrieben | Der Live-Sync ist abgebrochen, der Job rechnet weiter | den Job nicht anfassen, die Daten bleiben im Ordner. Den Live-Sync nicht einfach neu starten, ob W&B die Punkte dann doppelt anlegt, ist nicht ausprobiert. In der Gruppe melden. |
| Der Job wartet länger als einen Tag (`PD`) | der Cluster ist voll | in der Gruppe besprechen. Die Person, die abgeschickt hat, kann ihn mit `scancel <Job-ID>` löschen und mit `--nodes=1` statt `--nodes=2` neu abschicken. Dann startet er eher, braucht aber doppelt so lange. |
| Mail, dass der Workspace in 7 Tagen abläuft | Workspace läuft ab | die Person mit dem Workspace verlängert (Abschnitt 1) |
| Die Restzeit im Log ist länger als die Zeit, die wir noch haben | das Budget passt nicht | früher beenden (2.7) |

Nach einem Absturz macht ein neu abgeschickter Job immer beim letzten Stand weiter, der höchstens 30 Minuten alt ist. Neu abschicken schadet also nie, wenn kein anderer Job an dem Lauf rechnet oder wartet, `squeue --name=sota2-pretrain` also leer ist.

## 4. Auf DACHS

DACHS ist nur zum Ausweichen da, wenn der bwUniCluster länger nicht geht. Die Abschnitte oben gelten auch dort, mit den Abweichungen hier. Es darf trotzdem nur eine Kette laufen, auf beiden Clustern zusammen. Das Wichtigste auf einer Seite steht in der [Kurzanleitung](dachs-kurzanleitung.md).

Wir nutzen die Partition `gpu1`: 45 Knoten mit je einer L40S (48 GB), 48 Kernen und 384 GB Hauptspeicher. Ein Job darf bis zu 16 Knoten und 72 Stunden nutzen. Ohne `--mem` bekommt ein Job nur 5 GB Hauptspeicher, deshalb steht `--mem` in jedem Befehl unten. Werktags von 8 bis 20 Uhr hält der JupyterHub 4 Knoten fest.

DACHS und der bwUniCluster sehen den Workspace des anderen nicht. Zieht der Lauf mitten drin um, kommen `last.pt` und alle Token-Dateien unverändert mit, unter denselben Namen in `$SOTA2_CHECKPOINT_DIR/hauptlauf` und `$SOTA2_DATA_DIR/tokens/hauptlauf`. Danach macht er mit dem Befehl des neuen Clusters weiter.

### Zu Abschnitt 0: Konto und Prüf-Jobs

Konto und Login wie in [dachs.md](dachs.md): in bwIDM den Dienst DACHS registrieren, dann `ssh of_<HSO-Kürzel>@dachs-login.hs-esslingen.de`. Die Prüf-Jobs brauchen keine Partition, `gpu1` ist voreingestellt:

```bash
sbatch slurm/check.sbatch
```

```bash
sbatch --nodes=2 slurm/check.sbatch
```

Der erste zeigt wie in Abschnitt 0 in der Zeile `internet`, ob die Rechenknoten ins Internet kommen. Der zweite prüft das Netz zwischen zwei Knoten. In seinem Log steht `all_reduce über 2 Prozesse: 3 (erwartet 3)`, und in einer der Zeilen mit `NCCL INFO` steht `Using network IB`. Steht dort `Using network Socket`, läuft NCCL über Ethernet statt über InfiniBand, und der Hauptlauf würde deutlich langsamer. Dann vor dem Start in der Gruppe melden.

Am 20.12.2026 lief beides durch: L40S mit bf16 und Flash Attention, und zwischen zwei Knoten `Using network IB`. Das Internet auf den Rechenknoten ist aber unzuverlässig. Derselbe Knoten meldete erst `api.wandb.ai nein` und kurz danach `ja`. Startet ein Job W&B online und bekommt keine Verbindung, bricht er nach spätestens 90 Sekunden ab. Auf DACHS kommt deshalb immer `export WANDB_MODE=offline` in die `~/.bashrc`, vor dem ersten `sbatch`, und es gilt der Offline-Fall in Abschnitt 3. `sbatch` übernimmt die Variablen beim Abschicken. Jobs, die schon vorher abgeschickt wurden und noch warten, starten W&B also online. Sie müssen mit `scancel <Job-ID>` gelöscht und neu abgeschickt werden.

### Zu Abschnitt 1: Workspace

Die Befehle sind dieselben und klappen dort wie beschrieben, ausprobiert am 20.12.2026: `ws_allocate sota2 60` gibt die vollen 60 Tage mit drei Verlängerungen, und `setfacl` funktioniert. `ws_list` zeigt, bis wann der Workspace läuft.

Gebraucht werden rund 270 GB: 143 GB Parquet, 100 GB Tokens und `last.pt` beim Sichern zweimal. Wie viel die Hochschule auf BeeGFS noch frei hat, lässt sich nicht abfragen: `beegfs-ctl --getquota` dürfen nur Admins aufrufen, und `df -h` zeigt nur das ganze Dateisystem. Ist die Grenze erreicht, steht im Log `Disk quota exceeded`.

`du -sh` zeigt auf DACHS weniger an, als die Dateien groß sind. Nach dem Download in 2.2 waren es 62G statt 81G für FineWeb-Edu und 45G statt 53G für DCLM. Die Dateien waren trotzdem vollständig, ihre Gesamtgröße stimmte auf das Byte mit Hugging Face überein. Die echte Größe zeigt `du -sh --apparent-size`, wie in 2.2 und 2.3.

### Zu 2.3: Tokenisieren

DACHS hat keine CPU-Partition. Der Job läuft deshalb auf einem GPU-Knoten und nimmt alle 48 Kerne. Er bekommt mehr Zeit, weil weniger Dateien gleichzeitig dran sind als mit 96 Kernen:

```bash
sbatch --partition=gpu1 --gres=gpu:1 --cpus-per-task=48 --mem=256G --time=12:00:00 slurm/prepare-tokens.sbatch \
  --train "$SOTA2_DATA_DIR/fineweb-edu/sample/100BT/00[0-3]_*.parquet" \
          "$SOTA2_DATA_DIR/dclm/data/train-000[01]?-of-00100.parquet" \
  --val "$SOTA2_DATA_DIR/fineweb-edu/sample/100BT/013_00009.parquet" \
  --out "$SOTA2_DATA_DIR/tokens/hauptlauf"
```

Am 20.12.2026 war der Job nach 15 Minuten fertig, die 12 Stunden sind also reichlich bemessen.

### Zu 2.4: Kette testen

```bash
SOTA2_STOP_MINUTES=5 sbatch --partition=gpu1 --nodes=1 --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=00:15:00 \
  --mail-user="$SOTA2_MAIL" slurm/pretrain.sbatch --config configs/smoke-pretrain.toml
```

Der Rest wie in 2.4. Am 20.12.2026 lief der Test durch: Job 1 pausierte bei Schritt 546, Job 2 machte mit `Fortgesetzt bei Schritt 546` weiter und endete nach `STOP` mit `Angehalten (STOP)`. Ein Job 3 kam nicht.

### Zu 2.5 bis 2.8: Hauptlauf abschicken, fortsetzen, früher beenden, verlängern

Mit 8 Knoten und kleineren Micro-Batches, weil die L40S nur 48 GB hat:

```bash
sbatch --partition=gpu1 --nodes=8 --gres=gpu:1 --cpus-per-task=16 --mem=64G --mail-user="$SOTA2_MAIL" \
  slurm/pretrain.sbatch --config configs/hauptlauf.toml --micro-batch-size 4
```

- Dieser Befehl ersetzt auf DACHS den aus 2.5, auch beim Fortsetzen (2.6) und beim früheren Beenden (2.7, dann mit `--tokens …` am Ende).
- `--micro-batch-size 4` muss bei jedem Abschicken dabei sein, sonst nimmt der Lauf die 8 aus der Config. Die Kette gibt die Option von selbst an ihre Nachfolger weiter.
- Bricht der Job mit `OutOfMemoryError` ab, mit `--micro-batch-size 2` statt 4 neu abschicken.
- Im Log steht beim Start `Neuer Lauf, 8 GPUs, Accumulation 16, Budget 40000000000 Tokens`. So lief der Hauptlauf am 21.12.2026 an.
- In der ersten Stunde gemessen: rund 126 000 Tokens/s, also 0,45 Mrd. Tokens pro Stunde. 40 Mrd. Tokens brauchen damit rund 88 Stunden, also zwei Jobs der Kette. Job 1 schafft etwa 32 Mrd. Liegt der Wert länger als eine Stunde unter 100 000, gilt die Zeile dazu in der Tabelle in Abschnitt 3.
- Mit `--nodes=16` geht es fast doppelt so schnell, so viele freie Knoten gibt es aber seltener. `sinfo_t_idle` zeigt, wie viele gerade frei sind. Die Knotenzahl darf sich beim Fortsetzen ändern: Die Batchgröße bleibt 512 und die Reihenfolge der Daten gleich, nur die Accumulation passt sich an. So steht es im Code, ausprobiert ist es nicht.
- Wartet der Job länger als einen Tag, mit `--nodes=4` statt 8 neu abschicken.
- Job 1 pausierte am 24.12.2026 an der 72-Stunden-Grenze bei Schritt 28 835, also nach 30,2 Mrd. Tokens. Das sind rund 400 Schritte oder 0,42 Mrd. Tokens pro Stunde, mit Start, Validierung und Checkpoints. Ein Job der Kette schafft damit rund 30 Mrd. Tokens. Für den Nachfolger schätzte `squeue --start` rund einen Tag Wartezeit.
- Verlängern (2.8) geht hier genauso, das Skript läuft auf dem Login-Knoten. `sinfo` dürfen Nutzer auf DACHS nicht aufrufen (`Access/permission denied`), `squeue` und `scontrol show job` schon.

### Zu 2.9: Nach dem Hauptlauf

Sichern wie dort, nur vom Login-Knoten von DACHS. Jedes `scp` fragt nach OTP und Service-Passwort:

```bash
scp of_<HSO-Kürzel>@dachs-login.hs-esslingen.de:<Pfad>/checkpoints/hauptlauf/last.pt .
```

`slurm/train_instruct.sbatch` ist schon auf DACHS eingestellt, mit einer GPU pro Knoten. Die 32 Gespräche pro Schritt teilen sich auf die GPUs auf, mit 8 Knoten sind es 4 pro GPU wie im Pre-Training. Jeder Prozess hält ganz smol-smoltalk im Speicher, rund 22 GB, dafür reichen 64 GB. Gerechnet, nicht gemessen, dauert das Instruct-Tuning rund 5 Stunden. Es kann nicht fortsetzen, deshalb bekommt es trotzdem 24 Stunden:

```bash
sbatch --nodes=8 --mem=64G --time=24:00:00 slurm/train_instruct.sbatch \
  --config configs/instruct-hauptlauf.toml --init "$SOTA2_CHECKPOINT_DIR/hauptlauf/last.pt"
```

Schon während des Vortrainings eingereiht, wie in 2.9:

```bash
SOTA2_WAIT_FOR_DONE=1 sbatch --dependency=afterok:<Job-ID> --kill-on-invalid-dep=yes \
  --mail-type=END,FAIL --mail-user="$SOTA2_MAIL" --nodes=8 --mem=64G --time=24:00:00 \
  slurm/train_instruct.sbatch --config configs/instruct-hauptlauf.toml \
  --init "$SOTA2_CHECKPOINT_DIR/hauptlauf/last.pt"
```

Das Ergebnis heißt dann `instruct-hauptlauf-gpus8.pth` und liegt direkt in `$SOTA2_CHECKPOINT_DIR`.
