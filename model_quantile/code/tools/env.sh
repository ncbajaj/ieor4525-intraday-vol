# project-local env: keep caches/temp inside the project, never Mac /tmp
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TMPDIR="$P/tmp" UV_CACHE_DIR="$P/.cache/uv" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$P/.cache/mpl" XDG_CACHE_HOME="$P/.cache" JUPYTER_RUNTIME_DIR="$P/.cache/jupyter_runtime" IPYTHONDIR="$P/.cache/ipython" JUPYTER_DATA_DIR="$P/.cache/jupyter_data"
