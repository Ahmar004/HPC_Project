#!/usr/bin/env bash
set -euo pipefail

# Usage: ./rename_size3x.sh [-n] [-f]
#   -n  dry-run: show what would be done
#   -f  force: overwrite target files if they already exist

dryrun=0
force=0

while getopts "nf" opt; do
  case "$opt" in
    n) dryrun=1 ;;
    f) force=1 ;;
    *) echo "Usage: $0 [-n] [-f]"; exit 1 ;;
  esac
done
shift $((OPTIND-1))

shopt -s nullglob
for f in *_size3x.pgm; do
  # skip if no match
  [ -e "$f" ] || continue

  dest="${f/_size3x/}"   # remove first occurrence of _size3x

  # sanity check: if dest same as source skip
  if [ "$f" = "$dest" ]; then
    echo "Skipping (no change): $f"
    continue
  fi

  # if dest exists and not forcing, skip
  if [ -e "$dest" ] && [ "$force" -eq 0 ]; then
    echo "Skipping $f -> $dest (target exists). Use -f to overwrite."
    continue
  fi

  if [ "$dryrun" -eq 1 ]; then
    echo "Would rename: '$f' -> '$dest'"
  else
    echo "Renaming: '$f' -> '$dest'"
    mv -v -- "$f" "$dest"
  fi
done

