#!/usr/bin/env bash
# Copyright (c) Nex-AGI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Default: paired CPU benchmark only. A training launch always requires an explicit mode.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mode=${1:-micro}
if (( $# )); then shift; fi
case "$mode" in
  micro)
    output=${OUT_DIR:-$root}/codec_$(date +%Y%m%d_%H%M%S)_$$.csv
    printf 'CPU only; default output: %s (override with --output)\n' "$output"
    exec "${PYTHON:-python3}" scripts/benchmark_crossdc_delta.py --output "$output" "$@"
    ;;
  http)
    if (( $# != 1 )); then
      printf 'Usage: bash %s http full|overwrite_zlib|xor_zlib|sparse_element|tile_uint16\n' "$0" >&2
      exit 2
    fi
    case "$1" in
      full) export ENABLE_DELTA=False DELTA_CODEC=overwrite_zlib ;;
      overwrite_zlib|xor_zlib|sparse_element|tile_uint16) export ENABLE_DELTA=True DELTA_CODEC="$1" ;;
      *) printf 'Unknown codec: %s\n' "$1" >&2; exit 2 ;;
    esac
    export VERL_DIR="$root" BW_MBPS=0 FORWARD_MODE=tree CROSSDC_PROFILE=True
    export OUT_DIR="${OUT_DIR:-/root/work/exp/crossdc_${1}_$(date +%Y%m%d_%H%M%S)_$$}"
    if [[ -e "$OUT_DIR" ]]; then
      printf 'Choose a new OUT_DIR: %s already exists\n' "$OUT_DIR" >&2
      exit 2
    fi
    exec bash examples/ascend_extras/run_separate_async_crossdc_e2e.sh
    ;;
  *) printf 'Usage: bash %s [micro [options] | http CODEC]\n' "$0" >&2; exit 2 ;;
esac
