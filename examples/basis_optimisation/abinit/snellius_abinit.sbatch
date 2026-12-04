#!/bin/bash
#SBATCH --job-name=abi_ref
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=24
#SBATCH --time=00:30:00
#SBATCH --output=abinit_%j.out
# Plane-wave references of the basis optimisation examples. ABINIT must be built with libpsml.
# Submit from this directory: sbatch snellius_abinit.sbatch   (ABINIT=/path/to/abinit to override)
set -uo pipefail
module purge
module load 2025 HDF5/1.14.6-gompi-2025a netCDF-Fortran/4.6.2-gompi-2025a libxc/7.0.0-GCC-14.2.0 ELPA/2025.01.002-foss-2025a
export LD_LIBRARY_PATH="$HOME/programs/libpsml/lib64:$LD_LIBRARY_PATH"
ABINIT="${ABINIT:-$HOME/programs/abinit/build26/src/98_main/abinit}"
mkdir -p pseudos && cp ../../pseudos/Si.psml ../../pseudos/C.psml pseudos/
for s in si sic; do
  mkdir -p ${s}_out ${s}_tmp ${s}_in
  rm -f ${s}.abo ${s}.log
  srun "$ABINIT" ${s}.abi > ${s}.log 2>&1 || echo "ABINIT failed for $s"
  grep -E "^ +etotal[0-9]+ " ${s}.abo | head -12
done
