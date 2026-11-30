#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    printf 'Usage: %s N [gpu_min_rows] [--check]\n' "$0"
    exit 0
fi
if [[ $# == 0 ]]; then
    printf 'Usage: %s N [gpu_min_rows] [--check]\n' "$0" >&2
    exit 2
fi

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$source_dir/../../.." && pwd)
output="$repo/output"
build="$output/hybrid_cuda_build"
if [[ ! -f $output/A.csv || ! -f $output/B.csv ]]; then
    echo "Expected shared output/A.csv and output/B.csv." >&2
    exit 1
fi

options=(-DCMAKE_BUILD_TYPE=Release "-DHYBRID_ENABLE_CUDA=${HYBRID_ENABLE_CUDA:-ON}")
if [[ -n ${CUDA_ARCHITECTURES:-} ]]; then
    options+=("-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES")
fi
cmake -S "$source_dir" -B "$build" "${options[@]}"
cmake --build "$build" --config Release --parallel

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OMP_DYNAMIC="${OMP_DYNAMIC:-FALSE}"
placement=(--bind-to none)
if [[ -n ${MPI_HOSTFILE:-} ]]; then
    placement=(--hostfile "$(realpath -- "$MPI_HOSTFILE")"
               --map-by "ppr:1:node:PE=$OMP_NUM_THREADS" --bind-to core)
fi
cd -- "$output"
TIMEFORMAT='whole_seconds=%3R'
time mpirun "${placement[@]}" -np "${MPI_RANKS:-1}" "$build/hybrid_cuda" "$@"
