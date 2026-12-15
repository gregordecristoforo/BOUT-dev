#!/bin/bash
# Run one case of the reduced Dommaschk test (see README.md).
#
#   HERMES=/path/to/hermes-3 ./run.sh CASE [NPROCS] [extra BOUT++ options...]
#
#   CASE   A  no preconditioner (baseline, same conduction operator)
#          C  fci preconditioner (solver:cvode_precon_method=user)
#   NPROCS MPI ranks, default 8
#
# Output goes to runs/CASE (overwritten). Profiling, e.g.:
#   PETSC_OPTIONS="-log_view :petsc_log.txt" HERMES=... ./run.sh C
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
GRID=$HERE/dommaschk_36_8_128.fci.petsc.grid.nc

: "${HERMES:?set HERMES to the hermes-3 executable}"
case=${1:?usage: run.sh A|C [NPROCS] [options...]}
nprocs=${2:-8}
shift $(( $# >= 2 ? 2 : 1 ))

case $case in
  A) opts=() ;;
  C) opts=(solver:cvode_precon_method=user) ;;
  *) echo "unknown case '$case' (A or C)"; exit 1 ;;
esac

[ -f "$GRID" ] || { echo "grid missing: run 'python create_grid.py' in $HERE first"; exit 1; }

dir=$HERE/runs/$case
rm -rf "$dir"; mkdir -p "$dir"
cp "$HERE/BOUT.inp" "$dir/"
cd "$dir"
cmd=(mpirun -np "$nprocs" "$HERMES" -d . -q "mesh:file=$GRID" "${opts[@]}" "$@")
echo "${cmd[*]}" > cmdline

start=$(date +%s)
"${cmd[@]}" > run.log 2>&1
rc=$?
echo "case $case: exit $rc, wall $(( $(date +%s) - start )) s"
# diagnose prints a cumulative summary after every output; the last one is the total
grep -h "CVODE: nsteps" BOUT.log.0 2>/dev/null | tail -1 | grep . || echo "no CVODE summary, see $dir/run.log"
exit $rc
