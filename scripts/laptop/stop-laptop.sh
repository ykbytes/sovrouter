#!/usr/bin/env bash
set -euo pipefail

CONF_DIR="${SYNAPSEGATE_CONF_DIR:-$HOME/.config/synapsegate}"
PID_FILE="${CONF_DIR}/synapsegate.pid"

if [[ ! -f "$PID_FILE" ]]; then
  echo "No PID file found at $PID_FILE"
  exit 0
fi

PID="$(cat "$PID_FILE")"
if kill -0 "$PID" 2>/dev/null; then
  kill "$PID"
  for _ in $(seq 1 20); do
    kill -0 "$PID" 2>/dev/null || break
    sleep 0.25
  done
  echo "Stopped synapsegate-proxy (PID $PID)"
else
  echo "Process $PID is not running"
fi
rm -f "$PID_FILE"
