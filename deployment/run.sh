#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD/bin:${LD_LIBRARY_PATH:-}"
if [[ -f /usr/lib/aarch64-linux-gnu/libstdc++.so.6 ]]; then
    export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec "${PYTHON:-python3}" -B run.py "$@"
