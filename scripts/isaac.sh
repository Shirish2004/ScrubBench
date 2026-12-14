#!/usr/bin/env bash
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC_DIR="${ISAAC_DIR:-$HOME/isaacsim}"
[ -x "$ISAAC_DIR/python.sh" ] || { echo "Isaac Sim not found at $ISAAC_DIR (set ISAAC_DIR)" >&2; exit 2; }
if [ -z "${SCRUBBENCH_DISPLAY_KEEP:-}" ] && [ -S /tmp/.X11-unix/X1 ] && [[ "${DISPLAY:-}" == localhost:* || -z "${DISPLAY:-}" ]]; then
  export DISPLAY=:1
fi
exec env -u PYTHONPATH -u PYTHONHOME -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u VIRTUAL_ENV -u PIXI_PROJECT_ROOT \
  -u LD_LIBRARY_PATH -u AMENT_PREFIX_PATH \
  PYTHONPATH="$ROOT${SCRUBBENCH_PYTHONPATH:+:$SCRUBBENCH_PYTHONPATH}" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
  SCRUBBENCH_ROOT="$ROOT" "$ISAAC_DIR/python.sh" "$@"
