#!/bin/bash
#SBATCH --job-name=basis_opt
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Production basis optimisation and assessment on a genoa node.
# Submit from examples/basis_optimisation:
#   sbatch --export=ALL,TASK=optimise,SYSTEM=si,PRESSURE=0.05 snellius.sbatch
#   sbatch --export=ALL,TASK=assess,SYSTEM=si snellius.sbatch
#   sbatch --export=ALL,TASK=verify,SYSTEM=si,PRESSURE=0.05 snellius.sbatch
set -uo pipefail
module purge
module load 2024 libxc/6.2.2-GCC-13.3.0 Python/3.12.3-GCCcore-13.3.0
PY="${JSIESTA_PY:-$HOME/wdir/venvs/jsiesta_cpu/bin/python}"
ROOT="$(cd ../.. && pwd)"
export JSIESTA_FFI_LIB="$ROOT/cpp/build_cpu/libjsiesta_ffi.so" JAX_PLATFORMS=cpu JAX_ENABLE_X64=True PYTHONPATH="$ROOT"
export OMP_NUM_THREADS=24
case "${TASK:?}" in
  optimise) "$PY" optimise.py "${SYSTEM:?}" "${PRESSURE:?}" ;;
  assess)   "$PY" assess.py "${SYSTEM:?}" ;;
  verify)   "$PY" verify.py "${SYSTEM:?}" "${PRESSURE:?}" ;;
esac
