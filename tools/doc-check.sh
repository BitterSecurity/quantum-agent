#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Every library must document without warnings; the published ones must also document their
# crate roots and public modules.
libs=()
while read -r name; do libs+=(-p "$name"); done < <(cargo metadata --no-deps --format-version 1 \
  | jq -r '.packages[] | select(any(.targets[].kind[]; . == "lib" or . == "proc-macro")) | .name' | sort)
published=()
while read -r name; do published+=(-p "$name"); done < <(cargo metadata --no-deps --format-version 1 \
  | jq -r '.packages[] | select(.publish != [] and any(.targets[].kind[]; . == "lib" or . == "proc-macro")) | .name' | sort)
bad=0
for label in "default features" "all features"; do
  features=()
  [ "$label" = "all features" ] && features=(--all-features)
  echo "-- cargo doc -D warnings ($label)"
  RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --locked "${libs[@]}" "${features[@]}"

  json=$(RUSTDOCFLAGS="--force-warn missing_docs" cargo doc --no-deps --locked "${published[@]}" "${features[@]}" --message-format=json \
    | jq -c 'select(.reason == "compiler-message" and .message.code.code == "missing_docs")
      | {crate: .target.name, msg: .message.message,
         at: (.message.spans[] | select(.is_primary) | "\(.file_name):\(.line_start)")}' | sort -u)
  missing=$(jq -r 'select(.msg == "missing documentation for the crate" or .msg == "missing documentation for a module") | "\(.at): \(.msg)"' <<<"$json")
  if [ -n "$missing" ]; then
    echo "crate roots or public modules without docs ($label):" >&2
    echo "$missing" >&2
    bad=1
  fi
  echo "public items without docs ($label):"
  jq -r '.crate' <<<"$json" | sort | uniq -c | sed 's/^/  /'
  echo "  total $(grep -c . <<<"$json" || true)"
done
[ "$bad" = 0 ] || exit 1
echo "doc: OK"
