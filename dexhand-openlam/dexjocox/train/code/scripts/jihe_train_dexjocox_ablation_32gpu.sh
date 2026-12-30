#!/usr/bin/env bash
# Historical filename retained for Jihe jobs. The resolved recipe determines the GPU layout.
set -euo pipefail
number=${1:?Expected experiment ID 1..6}
shift
case "$number" in 1|2|3|4|5|6) ;; *) echo 'Expected experiment ID 1..6' >&2; exit 2 ;; esac
code=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$code/scripts/dexjocox_environment.sh"
if [[ -n ${OPENWAM_LA_FROZEN_STATS:-} ]]; then export DEXJOCO_EXPLICIT_STATS=1; fi
dexjocox_environment "$code"
dexjocox_experiment_environment "$number"
exec "$python" "$code/scripts/launch_dexjocox.py" "$@"
