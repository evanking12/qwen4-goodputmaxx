#!/usr/bin/env bash
# Download fixed public data, the official IFEval scorer and English sentence tables.
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$base/.data"
cd "$base/.data"
if [[ ! -x env/bin/python ]]; then
  python3 -I -m venv --without-pip env
fi
origin=https://raw.githubusercontent.com
while read -r hash path; do
  case "$path" in
    gsm8k.jsonl) url=$origin/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl ;;
    cruxeval.jsonl) url=$origin/facebookresearch/cruxeval/190faf16d175b5847b0af05d937872b1fb395942/data/cruxeval.jsonl ;;
    ifeval-src/*) url=$origin/google-research/google-research/e6890f85757dd84e27ca6df2dd30651dafad28e0/${path#ifeval-src/} ;;
    punkt_tab.zip) url=$origin/nltk/nltk_data/4f15a3d89eefe9748ec1c05be495d91289197155/packages/tokenizers/punkt_tab.zip ;;
    *) exit 1 ;;
  esac
  if [[ ! -e "$path" ]]; then
    mkdir -p "$(dirname "$path")"
    curl --retry 2 -fsSL "$url" -o "$path.download"
    printf '%s  %s\n' "$hash" "$path.download" | sha256sum --check --quiet
    mv "$path.download" "$path"
  fi
done < "$base/sources.sha256"
sha256sum --check --quiet "$base/sources.sha256"
umask 022
env/bin/python - <<'PY'
from pathlib import Path
from zipfile import ZipFile
out = Path('nltk_data/tokenizers')
with ZipFile('punkt_tab.zip') as z:
    for item in z.namelist():
        if item.startswith('punkt_tab/english/') and not item.endswith('/'):
            path = out/item
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists() or path.read_bytes() != z.read(item):
                path.write_bytes(z.read(item))
PY
python3 -m pip --python env/bin/python install --disable-pip-version-check --only-binary=:all: --no-binary=langdetect -r "$base/requirements.txt"
python3 -m pip --python env/bin/python check
