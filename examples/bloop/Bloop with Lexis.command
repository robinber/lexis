#!/usr/bin/env bash
# Launch only the opt-in Lexis build, leaving the installed Bloop untouched.
# Keep .local/bloop-core, .local/bloop-proofread and BLOOP_CORE_* unchanged;
# the external Bloop feat/core-dictation build reads those exact names.
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
binary="$root/.local/bloop-core"
export BLOOP_CORE_CORRECTION=0
check=(--language fr)
case "$#" in
    0) ;;
    1)
        if [[ "$1" == "--proofread" ]]; then
            binary="$root/.local/bloop-proofread"
            export BLOOP_CORE_CORRECTION=1
            check+=(--proofreader)
        else
            echo "Unknown option: $1. Usage: ${0##*/} [--proofread]" >&2
            exit 1
        fi
        ;;
    *)
        echo "Unexpected arguments: $*. Usage: ${0##*/} [--proofread]" >&2
        exit 1
        ;;
esac
if [[ ! -x "$binary" ]]; then
    echo "Configure the Bloop test binary. See docs/usage.md." >&2
    exit 1
fi
if pgrep -x Bloop >/dev/null; then
    echo "Quit Bloop from the menu bar, then run this launcher again." >&2
    exit 1
fi
health="$("$root/scripts/lexis" start)"
"$root/target/release/lexis-health" "${check[@]}" <<<"$health"
echo "Bloop uses Lexis. Hold Right Command to dictate."
export BLOOP_CORE_PORT=8765
exec "$binary"
