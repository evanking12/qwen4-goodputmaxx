#!/bin/bash
set -euo pipefail
export Q_MOE_BUILD="$(realpath -m "${Q_MOE_BUILD:-$(dirname "$0")/../scratch/desktop-tools}")"
cd "$(dirname "$0")"
umask 077
for name in CTX6_BLEND CTX6_PRICE CTX6_TRIM_MS CTX6_GROW_MS CTX6_LIMIT CTX6_TOOL_ONLY CTX6_BRANCH_MS; do
    unset "$name"
done
for header in tuned scale weights; do cmp "model/$header.hpp" "build/$header.hpp"; done
python3 -B -c 'import sys, pathlib, curve_guard; curve_guard.verify_sources(pathlib.Path(sys.argv[1]))' "$Q_MOE_BUILD"
c++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$Q_MOE_BUILD" ../adaptive/engine/test.cpp -o build/test_d6
build/test_d6
c++ -std=c++20 -O2 -Wall -Wextra -Werror -Ibuild -I"$Q_MOE_BUILD" test.cpp policy.cpp -o build/test
build/test
c++ -std=c++20 -O2 -Wall -Wextra -Werror -Ibuild -I../.build/base/source/engine/include -I"$Q_MOE_BUILD" check_model.cpp -o build/check_model
build/check_model /dev/null
