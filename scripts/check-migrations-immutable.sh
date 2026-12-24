#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

usage() {
  echo "usage: check-migrations-immutable.sh [--allow-missing-base] [base-ref]" >&2
  exit 2
}

allow_missing_base=0
base_ref=""
base_set=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --allow-missing-base)
      allow_missing_base=1
      shift
      ;;
    -*)
      usage
      ;;
    *)
      if [ "$base_set" -eq 1 ] || [ -z "$1" ]; then
        usage
      fi
      base_ref="$1"
      base_set=1
      shift
      ;;
  esac
done
base_ref="${base_ref:-origin/main}"

if ! git rev-parse --verify --quiet --end-of-options "$base_ref^{commit}" >/dev/null; then
  if [ "$allow_missing_base" -eq 1 ]; then
    echo "check-migrations-immutable: base ref '$base_ref' not found; skipping (--allow-missing-base)" >&2
    exit 0
  fi
  echo "check-migrations-immutable: base ref '$base_ref' not found; fetch it (git fetch <remote> <branch>) or pass --allow-missing-base to skip deliberately" >&2
  exit 1
fi

# Fork-only: an in-place change is allowed when the new content is exactly
# the upstream migration (path and blob id). V116 was changed in place on
# upstream release/3.7 before release; a boot repair in migrations.rs
# converts databases that applied the fork's original V116.
allowed_upstream_blobs=(
  "crates/ai-memory-store/migrations/V116__consolidation_chunk_progress.sql 1a1a68135dbed2ac60543d7ed01d3562a3974e9b"
)

# Fork-only: a migration may be withdrawn only when the shipped content is
# exactly the one listed (path and blob id). Upstream's V117 took the number of
# the fork's V117, whose indexes migrations.rs now creates at every boot, after
# forgetting the history row of databases that applied it.
allowed_withdrawn_blobs=(
  "crates/ai-memory-store/migrations/V117__agent_message_cursor_indexes.sql 2e6ede6492d76e37c1bcbf3f678937396a488ee8"
)

merge_base=$(git merge-base "$base_ref" HEAD)
status=0
while IFS= read -r path; do
  [[ -n "$path" ]] || continue
  blob=$(git rev-parse --verify --quiet "HEAD:$path" 2>/dev/null || true)
  for allowed in "${allowed_upstream_blobs[@]}"; do
    if [[ "$allowed" == "$path $blob" ]]; then
      continue 2
    fi
  done
  if [[ -z "$blob" ]]; then
    shipped=$(git rev-parse --verify --quiet "$merge_base:$path" 2>/dev/null || true)
    for allowed in "${allowed_withdrawn_blobs[@]}"; do
      if [[ "$allowed" == "$path $shipped" ]]; then
        continue 2
      fi
    done
  fi
  if git cat-file -e "$merge_base:$path" 2>/dev/null; then
    echo "existing migration changed: $path" >&2
    status=1
  fi
done < <(
  # Without --no-renames, a withdrawn migration that resembles a new one is
  # listed only under the new name.
  git diff --no-renames --name-only "$merge_base"...HEAD -- \
    'crates/ai-memory-store/migrations/V*.sql'
)

if (( status != 0 )); then
  echo "shipped migrations are immutable; add a new Vnn migration instead" >&2
fi
exit "$status"
