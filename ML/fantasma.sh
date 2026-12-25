#!/bin/bash
# Red desde cero contra el fantasma, con los JSON de src/motions_corregidas: NablaPO parejo -> PPO (mitad al azar, mitad a las peores).
#   fantasma.sh NOMBRE CAPAS     p. ej. fantasma.sh fantasma 256,128
# Se puede cortar y volver a lanzar: retoma en la etapa en que iba. No toca src/pi/policy.npz.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:-fantasma} CAPAS=${2:-256,128} R=ML/runs PY=$HOME/.venvs/plen2/bin/python
export PLEN_FISICA=cpu PYTHONUNBUFFERED=1 PLEN_COREOGRAFIAS=$PWD/src/motions_corregidas
[ -e "$R/$NAME.listo" ] && exit 0
if [ ! -e "$R/${NAME}_nabla.listo" ]; then
  echo "== $(date '+%F %T') etapa 1: NablaPO"
  "$HOME/.venvs/plen2-nabla/bin/nabla" ML/nabla.py --minutos 60 --envs 512 --relu --capas "$CAPAS" --paciencia 20 --name "${NAME}_nabla"
  touch "$R/${NAME}_nabla.listo"
fi
echo "== $(date '+%F %T') etapa 2: PPO"
resume=(); [ -e "$R/${NAME}_ppo/last.pt" ] && resume=(--resume)
"$PY" ML/train.py --hours 8 --envs 4096 --validar 50 --paciencia 20 --no-instalar --name "${NAME}_ppo" --desde "$R/${NAME}_nabla/last.npz" "${resume[@]}"
echo "== $(date '+%F %T') comparacion con robots nuevos"
"$PY" ML/evaluate.py --robots 24 --comparar src/pi/policy.npz "$R/${NAME}_nabla/last.npz" "$R/${NAME}_ppo/best.npz" | tee "$R/${NAME}_evaluacion.txt"
touch "$R/$NAME.listo"
echo "== $(date '+%F %T') listo"
