#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
upstream=https://github.com/dkaraush/tinyasr.git
export GIT_NO_REPLACE_OBJECTS=1

fail() { echo "Error: $*" >&2; exit 1; }

if [[ $# == 1 && $1 == --list ]]; then
  echo 'Pinned packs and language hints (use --list-languages for native codes):'
  cat model_packs.txt
  exit
fi
if (( $# == 0 )); then set -- en-fa; fi
files=(tinylid.bin silero_vad.onnx)
for pack in "$@"; do
  [[ $pack =~ ^[a-z]+(-[a-z]+)*$ ]] && grep -q "^$pack " model_packs.txt ||
    fail "Unknown pack '$pack'. Run bash scripts/setup.sh --list"
  [[ " ${files[*]} " != *" $pack.tzf "* ]] || fail "Duplicate pack '$pack'"
  files+=("$pack.tzf")
done

mkdir -p .deps
if [[ ! -d .deps/tinyasr/.git ]]; then
  git clone --depth=1 --filter=blob:none --no-checkout "$upstream" .deps/tinyasr
  (
    cd .deps/tinyasr
    if [[ $(git rev-parse HEAD) != "$revision" ]]; then
      git fetch --depth=1 --filter=blob:none origin "$revision"
    fi
    git sparse-checkout set --no-cone '/.gitignore' '/Cargo.toml' '/LICENSE' '/README.md' '/src/' '/include/'
    git checkout --detach "$revision"
  )
fi
cd .deps/tinyasr
[[ $(git remote get-url origin) == "$upstream" && $(git rev-parse HEAD) == "$revision" ]] &&
  git diff --quiet HEAD -- ||
  fail "Expected an unchanged $revision checkout from $upstream in .deps/tinyasr"

# Read only the chosen blobs from the pinned tree. Leave the existing sparse
# checkout and previously installed packs alone, including on repeated runs.
mkdir -p models
tmp=$(mktemp -d "$PWD/target-setup.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export TMPDIR="$tmp"
for file in "${files[@]}"; do
  blob=$(git rev-parse --verify "$revision:models/$file.gz")
  git cat-file blob "$blob" > "$tmp/$file.gz"
  [[ $(git hash-object --no-filters "$tmp/$file.gz") == "$blob" ]] ||
    fail "Git blob mismatch for $file.gz"
  case $file in
    en-fa.tzf) sha=026ec5da9f9eede7619f2c18e1fe2766a389dd6368f998572d2edc7cb9e36411 ;;
    silero_vad.onnx) sha=4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13 ;;
    tinylid.bin) sha=3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79 ;;
    *) sha= ;;
  esac
  if [[ -n $sha ]]; then
    (cd "$tmp" && echo "$sha  $file.gz" | sha256sum -c -)
  fi
  gzip -dc "$tmp/$file.gz" > "$tmp/$file"
  echo "Verified $file.gz ($blob)"
done

cargo build --release --features c-api --offline
cc -shared -o "$tmp/libtinyasr.so" -Wl,--whole-archive target/release/libtinyasr.a -Wl,--no-whole-archive -ldl -lpthread -lm
mv "$tmp/libtinyasr.so" target/release/
for file in "${files[@]}"; do
  mv "$tmp/$file" models/
done
