#!/bin/bash
# Prepara NablaEngine para ML/nabla.py en ~/.venvs/plen2-nabla, sin tocar el sistema. Reutiliza el PyTorch de ~/.venvs/plen2.
set -euo pipefail
DIR=$HOME/.venvs/plen2-nabla BASE=$HOME/.venvs/plen2/lib/python3.12/site-packages
WEB=https://developer.download.nvidia.com/compute/cuda/redist
[ -e "$DIR" ] && { echo "$DIR ya existe"; exit 1; }
uv venv -q -p 3.12 "$DIR"
uv pip install -q -p "$DIR/bin/python" "numpy>=2.2" mujoco==3.17.0 scipy
uv pip install -q -p "$DIR/bin/python" --no-deps nablaengine==1.0.5
echo "$BASE" > "$DIR/lib/python3.12/site-packages/zz_plen2.pth"
mkdir -p "$DIR/cuda" "$DIR/bajado" && cd "$DIR/bajado"
while read -r sum path; do
  curl -fsS "$WEB/$path" -o "$(basename "$path")"
  echo "$sum  $(basename "$path")" | sha256sum -c --quiet
  tar xf "$(basename "$path")" -C "$DIR/cuda" --strip-components=1
done <<'L'
840deff234d9bef20d6856439c49881cb4f29423b214f9ecd2fa59b7ac323817 cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.6.85-archive.tar.xz
f74689258a60fd9c5bdfa7679458527a55e22442691ba678dcfaeffbf4391ef9 cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.6.77-archive.tar.xz
L
rm -r "$DIR/bajado"
# Las GPU Pascal (Quadro P400, sm_61) no tienen __match_any_sync: se emula comparando los 32 carriles.
cat > "$DIR/pascal.h" <<'H'
#pragma once
#if defined(__CUDACC__) && defined(DK_PASCAL)
#include <cuda_runtime.h>
template <class T> __device__ __forceinline__ unsigned pascal_match_any(unsigned mask, T v) {
  unsigned out = 0;
  for (int r = 0; r < 32; r++) out |= (unsigned)(__shfl_sync(mask, v, r) == v) << r;
  return out & mask;
}
#define __match_any_sync pascal_match_any
#endif
H
cat > "$DIR/bin/nvcc" <<H
#!/bin/bash
extra=()
case "\$*" in *-arch=sm_6*.cu*) extra=(-DDK_PASCAL -include $DIR/pascal.h);; esac
exec $DIR/cuda/bin/nvcc -L$DIR/cuda/lib "\${extra[@]}" "\$@"
H
cat > "$DIR/bin/nabla" <<H
#!/bin/bash
export NVCC=$DIR/bin/nvcc DK_CACHE_DIR=$DIR/cache
exec $DIR/bin/python -u "\$@"
H
chmod +x "$DIR/bin/nvcc" "$DIR/bin/nabla"
echo "listo: $DIR/bin/nabla ML/nabla.py --minutos 10"
