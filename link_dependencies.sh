#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source_root=$(realpath "${1:?Pass the absolute path of the shared Stream directory}")
for path in full-test-clean/runtime full-test-clean/data full-test-clean/offline-archived phase-a/data; do
    test -d "$source_root/$path" || { echo "Missing $source_root/$path" >&2; exit 1; }
    if [[ -e "$path" || -L "$path" ]]; then
        [[ "$path" -ef "$source_root/$path" ]] || { echo "Existing path: $path" >&2; exit 1; }
    else
        ln -s "$source_root/$path" "$path"
    fi
done
