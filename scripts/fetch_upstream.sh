#!/usr/bin/env bash
# Clone (or update) official upstream repos into methods/upstream/<name>, pinned to the commit in methods/upstream/pins.tsv if present.
# usage: scripts/fetch_upstream.sh [name ...]   (default: all in repos.tsv).  Upstream code is NEVER edited in place (Agent.md Rule 8).
cd "$(dirname "$0")/../methods/upstream" || exit 1
want=" $* "
grep -v '^#' repos.tsv | while IFS=$'\t' read -r name url rest; do
  [ "$#" -gt 0 ] && [[ "$want" != *" $name "* ]] && continue
  pin=$(grep -P "^$name\t" pins.tsv 2>/dev/null | cut -f2)
  if [ ! -d "$name/.git" ]; then
    GIT_TERMINAL_PROMPT=0 timeout 600 git clone --quiet --no-recurse-submodules "$url" "$name" || { echo "FAIL clone $name"; continue; }
  fi
  [ -n "$pin" ] && git -C "$name" checkout --quiet "$pin" 2>/dev/null
  printf '%s\t%s\n' "$name" "$(git -C "$name" rev-parse HEAD)"
done
