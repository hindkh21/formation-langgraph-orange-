#!/usr/bin/env bash
# Copy the variables you filled in notebooks/my_key.env into the my_key.env of
# every project (and demo), so you only enter your LangSmith settings once.
#
# Every active line KEY=VALUE of notebooks/my_key.env is written into each
# target my_key.env:
#   - if the target already has KEY (active or commented out: "# KEY=..."),
#     that line is replaced;
#   - otherwise the line is appended at the end.
# Everything else in the target is kept (e.g. DATABASE_URL in PROJECT-02).
# LANGSMITH_PROJECT / LANGCHAIN_PROJECT are never copied: they conflict with
# the agent variables and stop tracing.
#
# Usage (from the unzipped training folder):
#   bash script/sync_my_key_env.sh [training_root]
#
#   training_root   Folder holding notebooks/ and the PROJECT-0N-*/ folders
#                   (default: the parent of this script's folder)

set -euo pipefail

ROOT="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
SOURCE="$ROOT/notebooks/my_key.env"
[[ -f "$SOURCE" ]] || { echo "✘ $SOURCE not found" >&2; exit 1; }

# Active KEY=VALUE lines of the source (comments and blank lines skipped).
LINES=()
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*= ]] || continue
  key="${BASH_REMATCH[1]}"
  if [[ "$key" == "LANGSMITH_PROJECT" || "$key" == "LANGCHAIN_PROJECT" ]]; then
    echo "⚠️  $key skipped: it conflicts with LANGSMITH_AGENT_ID / LANGSMITH_AGENT_ENVIRONMENT"
    continue
  fi
  LINES+=("$line")
done < "$SOURCE"

if [[ ${#LINES[@]} -eq 0 ]]; then
  echo "Nothing to copy: no active KEY=VALUE line in $SOURCE"
  exit 0
fi

TARGETS=()
while IFS= read -r f; do TARGETS+=("$f"); done < <(
  find "$ROOT" -name my_key.env -not -path "$ROOT/notebooks/*" | sort
)

for target in "${TARGETS[@]}"; do
  for line in "${LINES[@]}"; do
    key="${line%%=*}"; key="${key//[[:space:]]/}"
    KEY="$key" LINE="$line" awk '
      BEGIN { key = ENVIRON["KEY"]; line = ENVIRON["LINE"]; done = 0 }
      {
        probe = $0
        sub(/^[[:space:]]*#?[[:space:]]*/, "", probe)
        if (index(probe, key "=") == 1 || index(probe, key " =") == 1) {
          if (!done) { print line; done = 1 }   # replace the first match
          next                                   # drop any other match
        }
        print
      }
      END { if (!done) print line }
    ' "$target" > "$target.tmp" && mv "$target.tmp" "$target"
  done
  echo "✔ ${target#$ROOT/}"
done

echo "== ${#LINES[@]} variable(s) copied into ${#TARGETS[@]} file(s):"
for line in "${LINES[@]}"; do echo "   ${line%%=*}"; done
