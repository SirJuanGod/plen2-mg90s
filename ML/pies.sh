#!/bin/bash
# Afina una red para que no junte los pies, con los JSON de src/motions_corregidas_v2 y todas las coreografias por igual:
# NablaPO parejo -> PPO parejo desde los pesos de NablaPO.
#   pies.sh NOMBRE RED_DE_PARTIDA     p. ej. pies.sh pies ML/runs/fantasma_ppo/best.npz
# Se puede cortar y volver a lanzar: retoma en la etapa en que iba. No toca src/pi/policy.npz.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:?nombre} DESDE=${2:?red de partida} R=ML/runs PY=$HOME/.venvs/plen2/bin/python
export PLEN_FISICA=cpu PYTHONUNBUFFERED=1 PLEN_COREOGRAFIAS=${PLEN_COREOGRAFIAS:-$PWD/src/motions_corregidas_v2}
[ -e "$R/$NAME.listo" ] && exit 0
if [ ! -e "$R/${NAME}_nabla.listo" ]; then
  echo "== $(date '+%F %T') etapa 1: NablaPO"
  "$HOME/.venvs/plen2-nabla/bin/nabla" ML/nabla.py --minutos 60 --envs 512 --relu --paciencia 12 --desde "$DESDE" --name "${NAME}_nabla"
  touch "$R/${NAME}_nabla.listo"
fi
echo "== $(date '+%F %T') etapa 2: PPO parejo"
resume=(); [ -e "$R/${NAME}_ppo/last.pt" ] && resume=(--resume)
"$PY" ML/train.py --hours 8 --envs 4096 --parejo --validar 50 --paciencia 20 --no-instalar --name "${NAME}_ppo" --desde "$R/${NAME}_nabla/best.npz" "${resume[@]}"
echo "== $(date '+%F %T') comparacion con robots nuevos"
"$PY" ML/evaluate.py --robots 24 --comparar "$DESDE" "$R/${NAME}_nabla/best.npz" "$R/${NAME}_ppo/best.npz" | tee "$R/${NAME}_evaluacion.txt"
touch "$R/$NAME.listo"
echo "== $(date '+%F %T') listo"
