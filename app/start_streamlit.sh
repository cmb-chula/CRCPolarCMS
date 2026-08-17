#!/bin/sh
# Start CRCPolarCMS v2 locally. Do not hard-code a host or a user home path.
# Usage: ./start_streamlit.sh [--server.port 8501]
set -e
ROOT=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
cd "$ROOT"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export CRCPOLAR_DATA_DIR="${CRCPOLAR_DATA_DIR:-$HOME/.cache/crcpolarcms}"

if [ -x "$ROOT/.venv/bin/streamlit" ]; then
    STREAMLIT="$ROOT/.venv/bin/streamlit"
elif command -v streamlit >/dev/null 2>&1; then
    STREAMLIT="streamlit"
else
    echo "streamlit is not installed. See README.md." >&2
    exit 1
fi

exec "$STREAMLIT" run app.py \
    --server.headless true \
    --browser.gatherUsageStats false \
    "$@"
