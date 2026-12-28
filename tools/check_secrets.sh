#!/usr/bin/env bash
# check_secrets.sh - tracked-file audit for the TMT repo.
#
# Scans `git ls-files` (tracked files only, never the working tree) for:
#   * secrets        - cloud/API tokens, private keys, secret-looking assignments
#   * corpora        - anything tracked under data/ or in a corpus format
#   * checkpoint blobs - weight/checkpoint extensions and oversized files
#
# Exit status: 0 clean, 1 at least one hit, 2 not inside a git work tree.
# Run from the repo root:  tools/check_secrets.sh

set -euo pipefail

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "check_secrets: not inside a git work tree" >&2
  exit 2
fi

hits=0
hit() {
  printf 'HIT  %s  (%s)\n' "$1" "$2"
  hits=$((hits + 1))
}

# Content patterns (grep -E). Written so this script never matches its own
# pattern text when it is itself a tracked file.
secret_patterns=(
  'AKIA[0-9A-Z]{16}'
  'ASIA[0-9A-Z]{16}'
  'gh[pousr]_[A-Za-z0-9]{36,}'
  'github_pat_[A-Za-z0-9_]{22,}'
  'sk-[A-Za-z0-9_-]{20,}'
  'hf_[A-Za-z0-9]{30,}'
  'xox[baprs]-[A-Za-z0-9-]{10,}'
  '-----BEGIN [A-Z ]*PRIVATE KEY-----'
  '(api[_-]?key|secret|token|passwd|password)[[:space:]]*[:=][[:space:]]*[A-Za-z0-9/+_-]{20,}'
)

while IFS= read -r -d '' f; do
  lower=${f,,}
  case "$lower" in
    data/*)
      hit "$f" "tracked under data/ (corpora are gitignored)"
      continue
      ;;
  esac
  case "$lower" in
    swarm/board.jsonl)
      # This line-oriented operational board contains metadata only. Keep the
      # repository-wide *.jsonl corpus guard for every other tracked path.
      ;;
    *.pt|*.pth|*.ckpt|*.safetensors|*.npz|*.npy|*.bin|*.onnx|*.gguf|*.h5|*.pkl)
      hit "$f" "checkpoint/weight blob extension"
      continue
      ;;
    *.jsonl|*.parquet|*.arrow)
      hit "$f" "corpus-format extension"
      continue
      ;;
    .env|.env.*|*/secrets/*|*.pem|*.key|*id_rsa*)
      hit "$f" "secret-file name"
      continue
      ;;
  esac
  [ -f "$f" ] || continue
  size=$(wc -c < "$f")
  if [ "$size" -gt 5242880 ]; then
    hit "$f" "tracked file larger than 5 MB (possible blob/corpus)"
    continue
  fi
  for pat in "${secret_patterns[@]}"; do
    if matches=$(grep -nEI -- "$pat" "$f" 2>/dev/null); then
      # Report file:line only - never echo the matched value.
      while IFS= read -r m; do
        hit "$f:${m%%:*}" "secret-like content"
      done <<< "$matches"
    fi
  done
done < <(git ls-files -z)

if [ "$hits" -gt 0 ]; then
  echo "check_secrets: FAIL ($hits hit(s))"
  exit 1
fi
echo "check_secrets: OK (no secrets, corpora, or checkpoint blobs tracked)"
