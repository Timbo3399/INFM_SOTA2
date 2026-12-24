#!/bin/bash
# Startet für jeden neuen Ordner in wandb/ genau einen Live-Sync, damit W&B jeden
# Job der Kette zeigt, ohne dass jemand sich pro Job einloggt (WANDB_MODE=offline,
# Abschnitt 3 in docs/hauptlauf.md). Einmal auf dem Login-Knoten im eigenen Klon:
#   setsid nohup bash slurm/wandb-live.sh > logs/wandb-live.log 2>&1 < /dev/null &
# Beim ersten Start gelten alle vorhandenen Ordner als erledigt. Nach einem
# Neustart holt es nach, was inzwischen dazugekommen ist. Beenden:
#   pkill -u "$USER" -f slurm/wandb-live.sh
set -uo pipefail
cd "$(dirname "$0")/.."

marks=logs/wandb-live
first=0
if [[ ! -d "$marks" ]]; then
  first=1
  mkdir -p "$marks"
fi
exec 9> "$marks/.lock"
if ! flock -n 9; then
  echo "slurm/wandb-live.sh läuft schon" >&2
  exit 1
fi
if ((first)); then
  for dir in wandb/offline-run-*; do
    [[ -d "$dir" ]] && touch "$marks/${dir##*/}"
  done
fi
echo "$(date '+%F %T') Wartet auf neue Ordner in wandb/"
while true; do
  for dir in wandb/offline-run-*; do
    mark="$marks/${dir##*/}"
    [[ -d "$dir" ]] || continue
    # Ein zweiter Sync für denselben Ordner legte die Punkte doppelt an, deshalb
    # erst die Marke. set -C legt sie mit O_EXCL an: Auch ein Skript auf einem
    # anderen Login-Knoten, wo die Sperre oben vielleicht nicht gilt, kommt so
    # nicht zum Zug.
    (set -C && : > "$mark") 2> /dev/null || continue
    # 9>&-: Die Sperre bleibt beim Skript
    WANDB_MODE=online .venv/bin/wandb beta sync --live --yes "$dir" \
      > "$mark.log" 2>&1 9>&- &
    echo "$(date '+%F %T') Live-Sync für $dir, Log in $mark.log"
  done
  # Auch hier ohne Sperre, sonst hielte ein übrig gebliebenes sleep sie nach
  # pkill bis zu zehn Minuten fest
  sleep "${SOTA2_WANDB_POLL:-600}" 9>&-
done
