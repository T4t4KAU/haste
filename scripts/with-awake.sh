#!/bin/sh
# Keep macOS from idle-sleeping only for the lifetime of the requested benchmark.
set -eu
if [ "$#" -eq 0 ]; then
    echo "usage: $0 COMMAND [ARG ...]" >&2
    exit 2
fi
if [ "$(uname -s)" = Darwin ]; then
    exec caffeinate -i "$@"
fi
exec "$@"
