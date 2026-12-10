#!/usr/bin/env bash
# Install only in this checkout. Keep the native stack's existing hook intact.
set -eu
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
site="$repo/.venv/lib/python3.12/site-packages"
test -f "$site/_verl_shared_cache_defaults.py"
mkdir -p "$repo/.cache/triton"
tmp=$(mktemp "$site/.triton-hook.XXXXXXXX")
trap 'rm -f "$tmp"' EXIT
printf '%s\n' "$here" 'import _verl_persistent_triton' > "$tmp"
chmod 644 "$tmp"
mv "$tmp" "$site/00_verl_persistent_triton.pth"
