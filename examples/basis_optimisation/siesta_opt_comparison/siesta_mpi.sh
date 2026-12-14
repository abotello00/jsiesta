#!/usr/bin/env bash
# SIESTA command for siesta-opt: the input file of the working directory as an argument, standard input closed.
exec mpirun -n "${NP:-4}" "${SIESTA:-siesta}" input.fdf < /dev/null
