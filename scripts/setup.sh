#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
mkdir -p .deps
if [ ! -d .deps/tinyasr/.git ]; then
  git clone --depth=1 --filter=blob:none --sparse https://github.com/dkaraush/tinyasr.git .deps/tinyasr
fi
cd .deps/tinyasr
if [ "$(git rev-parse HEAD)" != "$revision" ]; then
  git fetch --depth=1 origin "$revision"
  git checkout --detach "$revision"
fi
git sparse-checkout set --no-cone '/*' '!/models/' '!/web/' '!/benchmark.svg' '/models/en-fa.tzf.gz' '/models/tinylid.bin.gz' '/models/silero_vad.onnx.gz'
sha256sum -c <<'HASHES'
026ec5da9f9eede7619f2c18e1fe2766a389dd6368f998572d2edc7cb9e36411  models/en-fa.tzf.gz
4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13  models/silero_vad.onnx.gz
3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79  models/tinylid.bin.gz
HASHES
cargo build --release --features c-api --offline
cc -shared -o target/release/libtinyasr.so -Wl,--whole-archive target/release/libtinyasr.a -Wl,--no-whole-archive -ldl -lpthread -lm
for f in models/en-fa.tzf.gz models/tinylid.bin.gz models/silero_vad.onnx.gz; do
  gzip -dc "$f" > "${f%.gz}.tmp"
  mv "${f%.gz}.tmp" "${f%.gz}"
done
