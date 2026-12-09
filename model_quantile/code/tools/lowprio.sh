#!/bin/bash
# Run a command at nice 19 with the project env. DYLD_LIBRARY_PATH (sklearn's bundled libomp, nothing installed)
# is set here, per run, because /usr/bin/nice is SIP-protected and strips DYLD_* variables.
P="$(cd "$(dirname "$0")/.." && pwd)"
source "$P/tools/env.sh"
export DYLD_LIBRARY_PATH="$P/.venv/lib/python3.12/site-packages/sklearn/.dylibs"
renice -n 19 -p $$ >/dev/null 2>&1
exec "$@"
