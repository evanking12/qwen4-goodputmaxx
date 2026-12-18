#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export BUILD_JOBS="${BUILD_JOBS:-2}"
export Q_MOE_BUILD="$PWD/.build/experts"
source_dir="$PWD/.build/base/source"
obj="$PWD/.build/base/legacy-build/obj"
# Match the private terminal API used by this checkout. Never reuse an
# existing build directory for a different upstream revision.
case "$(cat "$HOME/.local/share/strata/terminal/current/VERSION")" in
    0.1.83) base=engine ;;
    0.1.84) base=engine-0.2.34 ;;
    *) echo "Expected Strata 0.2.33 or 0.2.34." >&2; exit 1 ;;
esac
pin=$(cat "$base.revision")
if [[ ! -d "$source_dir/.git" ]]; then
    git init -q "$source_dir"
    git -C "$source_dir" fetch --depth=1 https://github.com/Niko1221/Strata.git "$pin"
    git -C "$source_dir" checkout --detach "$pin"
fi
[[ $(git -C "$source_dir" rev-parse HEAD) == "$pin" ]] || { echo 'Strata revision mismatch. Build in a fresh checkout.' >&2; exit 1; }
if git -C "$source_dir" diff --quiet HEAD -- engine; then
    git -C "$source_dir" apply "$PWD/$base.patch"
fi
git -C "$source_dir" -c core.abbrev=7 diff --no-ext-diff --no-color HEAD --binary -- engine | cmp - "$base.patch"
cmake -S "$source_dir/engine" -B "$obj" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON \
    -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite \
    -DCMAKE_CUDA_ARCHITECTURES=89-real -DCMAKE_CUDA_COMPILER="${NVCC:-/usr/local/cuda/bin/nvcc}"
cmake --build "$obj" --parallel "$BUILD_JOBS" --target strata
python3 -B kernels/build.py base objects desktop609 desktop1909
python3 -B scheduler/build.py
bash scheduler/test.sh
python3 -B scheduler/curve_guard.py "$Q_MOE_BUILD" scheduler/build/strata-context
install -Dm755 "$obj/strata" bin/strata
install -Dm755 "$Q_MOE_BUILD/strata" bin/adaptive/strata
for k in 609 1909; do
    install -Dm755 "$Q_MOE_BUILD/desktop$k" "bin/adaptive-$k/strata"
done
install -Dm755 scheduler/build/strata-context bin/adaptive-1909-tools/strata
sha256sum bin/adaptive-1909-tools/strata
