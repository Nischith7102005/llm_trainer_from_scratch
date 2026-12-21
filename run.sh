#!/usr/bin/env bash
# Start Forge on Linux, macOS, or Git Bash/WSL. run.py creates .venv and installs
# the dependencies on the first run; later runs start immediately.
set -euo pipefail
cd "$(dirname "$0")"

case "${OSTYPE:-}" in
  msys*|cygwin*) candidates=("py -3" "python" "python3") ;;  # Git Bash: "python3" is often the Microsoft Store stub
  *) candidates=("python3" "python") ;;
esac
for candidate in "${candidates[@]}"; do
  # shellcheck disable=SC2086
  if $candidate -c "import sys" >/dev/null 2>&1; then
    exec $candidate run.py "$@"
  fi
done
echo "Python 3 was not found. Install Python 3.10 or newer from https://www.python.org/downloads/ and run this again." >&2
exit 1
