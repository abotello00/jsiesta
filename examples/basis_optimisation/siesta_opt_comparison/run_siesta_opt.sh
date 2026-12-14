#!/usr/bin/env bash
# The SIESTA route of the timing comparison: siesta-opt (BOBYQA) driving SIESTA.
# Usage: SIESTA=/path/to/siesta SIESTA_OPT=/path/to/siesta-opt NP=4 ./run_siesta_opt.sh
# SIESTA is started by siesta_mpi.sh, which gives the input as an argument: with the input on standard input,
# as siesta-opt passes it, mpirun did not start SIESTA in the shell these runs were made from.
set -euo pipefail
cd "$(dirname "$0")/siesta_opt"
export OMP_NUM_THREADS=1
export NP="${NP:-4}" SIESTA="${SIESTA:-siesta}"
export SIESTA_OPT_CMD="$(cd .. && pwd)/siesta_mpi.sh"
rm -f checkpoint.json timing.jsonl
rm -rf results
start=$(date +%s.%N)
"${SIESTA_OPT:-siesta-opt}" -v run si.toml 2>&1 | tee run.log
end=$(date +%s.%N)
python3 -c "print(f'wall time {$end - $start:.1f} s')" | tee -a run.log
