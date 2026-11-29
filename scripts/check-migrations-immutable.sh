#!/usr/bin/env bash
set -euo pipefail

base_ref=${1:-origin/main}
if ! git rev-parse --verify --quiet "$base_ref^{commit}" >/dev/null; then
  echo "check-migrations-immutable: base ref '$base_ref' not found; skipping" >&2
  exit 0
fi

# Fork-only: an in-place change is allowed when the new content is exactly
# the upstream migration (path and blob id). V116 was changed in place on
# upstream release/3.7 before release; a boot repair in migrations.rs
# converts databases that applied the fork's original V116.
allowed_upstream_blobs=(
  "crates/ai-memory-store/migrations/V116__consolidation_chunk_progress.sql 1a1a68135dbed2ac60543d7ed01d3562a3974e9b"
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
  if git cat-file -e "$merge_base:$path" 2>/dev/null; then
    echo "existing migration changed: $path" >&2
    status=1
  fi
done < <(
  git diff --name-only "$merge_base"...HEAD -- \
    'crates/ai-memory-store/migrations/V*.sql'
)

if (( status != 0 )); then
  echo "shipped migrations are immutable; add a new Vnn migration instead" >&2
fi
exit "$status"
