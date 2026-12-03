#!/bin/bash
# Charge self-consistent cycle: Kohn-Sham steps with jsiesta and DMFT steps with TRIQS, coupled by files.
#
#   run_cycle.sh INPUT.fdf PSEUDO_DIR N_ONE_SHOT N_CSC [WORKDIR]
#
# Two environments are used in turn. Each is set up by a shell file that this script sources in a subshell:
#   ENV_JSIESTA  (default ./env_jsiesta.sh)  must make "python" the interpreter with jsiesta
#   ENV_TRIQS    (default ./env_triqs.sh)    must make "python" the interpreter with TRIQS and CTHYB
# Other settings: MPIRUN (default "mpirun"), BETA (40 /eV), CYCLES (Monte Carlo cycles per rank, 200000),
# CYCLES_CSC (the same during the charge cycle, default CYCLES), DMFT_PER_CSC (DMFT iterations per Kohn-Sham step, 1),
# MIX (fraction of the new density correction, 0.7), INTERACTION (1 computes the cRPA interaction in the first step;
# 0 expects LABEL.downfold.h5 in WORKDIR).
#
# Step 0: Kohn-Sham calculation (and interaction). Then N_ONE_SHOT DMFT iterations on the fixed Kohn-Sham bands
# (the "one-shot" result, kept in LABEL.dmft_oneshot.h5). Then N_CSC times: Kohn-Sham step with the density
# correction, DMFT iteration(s) on the new bands.
set -e
FDF=$1; PSEUDO=$2; N1=$3; N2=$4; WORK=${5:-.}
HERE=$(cd "$(dirname "$0")" && pwd)
ENV_JSIESTA=${ENV_JSIESTA:-./env_jsiesta.sh}; ENV_TRIQS=${ENV_TRIQS:-./env_triqs.sh}
MPIRUN=${MPIRUN:-mpirun}; BETA=${BETA:-40}; CYCLES=${CYCLES:-200000}; CYCLES_CSC=${CYCLES_CSC:-$CYCLES}
DMFT_PER_CSC=${DMFT_PER_CSC:-1}; MIX=${MIX:-0.7}; INTERACTION=${INTERACTION:-1}
LABEL=$(awk 'tolower($1)=="systemlabel"{print $2}' "$FDF")
mkdir -p "$WORK"

dft() { ( source "$ENV_JSIESTA"; python -u "$HERE/csc_dft_step.py" "$FDF" --pseudo-dir "$PSEUDO" --workdir "$WORK" --mix "$MIX" "$@" ); }
dmft() { ( source "$ENV_TRIQS"; $MPIRUN python -u "$HERE/triqs_dmft_step.py" --model "$WORK/$LABEL.downfold.h5" \
    --subspace "$WORK/$LABEL.subspace.h5" --state "$WORK/dmft_state.h5" --out "$WORK/$LABEL.dmft_out.h5" --beta "$BETA" "$@" ); }

if [ ! -f "$WORK/csc_state.pkl" ]; then
  if [ "$INTERACTION" = 1 ]; then dft --interaction > "$WORK/dft_000.log" 2>&1; else dft > "$WORK/dft_000.log" 2>&1; fi
  grep "^csc:\|^downfold:" "$WORK/dft_000.log"
fi
if [ ! -f "$WORK/$LABEL.dmft_oneshot.h5" ]; then
  dmft --iterations "$N1" --cycles "$CYCLES" > "$WORK/dmft_000.log" 2>&1
  grep "^dmft:" "$WORK/dmft_000.log"
  cp "$WORK/$LABEL.dmft_out.h5" "$WORK/$LABEL.dmft_oneshot.h5"
fi
for i in $(seq 1 "$N2"); do
  tag=$(printf "%03d" "$i")
  dft > "$WORK/dft_$tag.log" 2>&1
  grep "^csc:" "$WORK/dft_$tag.log"
  dmft --iterations "$DMFT_PER_CSC" --cycles "$CYCLES_CSC" > "$WORK/dmft_$tag.log" 2>&1
  grep "^dmft:" "$WORK/dmft_$tag.log"
  cp "$WORK/$LABEL.dmft_out.h5" "$WORK/$LABEL.dmft_out_$tag.h5"
done
