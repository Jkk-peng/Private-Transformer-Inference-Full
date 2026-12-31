#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "-v" ]]; then
  shift
fi

time_out=""
if [[ "${1:-}" == "-o" ]]; then
  time_out="$2"
  shift 2
fi

if [[ -n "$time_out" ]]; then
  mkdir -p "$(dirname "$time_out")"
  : > "$time_out"
fi

exec "$@"
