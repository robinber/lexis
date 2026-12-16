#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
echo "Speak when the microphone is active. Press Ctrl+C to finish."
exec "$here/lexis" --mic --profile codex --dictionary "$here/../examples/terminal.txt"
