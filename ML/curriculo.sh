#!/bin/bash
# Red nueva desde cero: NablaPO con curriculo (AdamW, ReLU, parada temprana) -> afinado con PPO (AdamW, parada temprana) -> comparacion.
# curriculo.sh NOMBRE parejo: NablaPO sin curriculo, con todas las coreografias por igual desde el principio.
# Se puede cortar y volver a lanzar: retoma en la etapa en que iba. No toca src/pi/policy.npz.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:-curriculo} R=ML/runs PY=$HOME/.venvs/plen2/bin/python
reparto=(--curriculo --paciencia 6)
[ "${2:-}" = parejo ] && reparto=(--paciencia 20)          # hasta 60 min: los equilibrios se aprenden tarde y la media baja antes
export PLEN_FISICA=cpu PYTHONUNBUFFERED=1
[ -e "$R/$NAME.listo" ] && exit 0
if [ ! -e "$R/${NAME}_nabla.listo" ]; then
  echo "== $(date '+%F %T') etapa 1: NablaPO"
  "$HOME/.venvs/plen2-nabla/bin/nabla" ML/nabla.py --minutos 60 --envs 512 --relu "${reparto[@]}" --name "${NAME}_nabla"
  touch "$R/${NAME}_nabla.listo"
fi
echo "== $(date '+%F %T') etapa 2: PPO"
# Parte de last y no de best: best gana en la media, pero aun no sabe los equilibrios sobre un pie, que PPO tarda mucho en descubrir.
resume=(); [ -e "$R/${NAME}_ppo/last.pt" ] && resume=(--resume)
"$PY" ML/train.py --hours 8 --envs 4096 --validar 50 --paciencia 20 --no-instalar --name "${NAME}_ppo" --desde "$R/${NAME}_nabla/last.npz" "${resume[@]}"
echo "== $(date '+%F %T') comparacion con robots nuevos"
"$PY" ML/evaluate.py --robots 24 --comparar src/pi/policy.npz "$R/${NAME}_nabla/last.npz" "$R/${NAME}_ppo/best.npz" | tee "$R/${NAME}_evaluacion.txt"
touch "$R/$NAME.listo"
echo "== $(date '+%F %T') listo"
