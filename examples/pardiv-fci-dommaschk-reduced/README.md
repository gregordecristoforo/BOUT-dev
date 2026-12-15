# Reduced Dommaschk case for the `fci` InvertParDiv backend

A realistic, stiff Hermes-3 run that exercises the `fci` parallel-conduction
preconditioner (`src/invert/pardiv/impls/fci/`), small enough for profiling.

- Physics as `hermes-3/examples/stellarator-3D/dommaschk-3D`: `e` and `h+` with
  `fixed_density, evolve_pressure, anomalous_diffusion`, Braginskii collisions and
  parallel conduction, `Tnorm = 150` eV.
- Grid 36 × 8 × 128 (the example uses 68 × 8 × 512), generated with the
  PetscOperators weights that `use_petsc_operator` and `[pardiv] type = fci` need.
  The grid that comes with the Hermes-3 example has no weights.
- `t = 2·10⁴` (2 outputs), 8 MPI ranks.

## Requirements

- BOUT-dev with PETSc and 3D metrics (`-DBOUT_USE_PETSC=ON -DBOUT_ENABLE_METRIC_3D=ON`),
  and Hermes-3 built against it. A Release build (`CMAKE_BUILD_TYPE=Release`, `CHECK=0`)
  for timings; Debug works too (C takes about 5 min).
- No Hermes-3 code changes: `EvolvePressure::precon` already uses `InvertParDiv`, and
  the backend is selected with `[pardiv] type = fci`.
- Python with `zoidberg` for the grid (e.g. `source ~/git/BOUT-dev/bout-venv/bin/activate`).

## Run

```bash
python create_grid.py                        # ~1 min, writes dommaschk_36_8_128.fci.petsc.grid.nc
export HERMES=/path/to/hermes-3/build/hermes-3
./run.sh C                                   # preconditioned
./run.sh A                                   # baseline without preconditioner
PETSC_OPTIONS="-log_view :petsc_log.txt" ./run.sh C   # with PETSc profile in runs/C/
```

`run.sh CASE [NPROCS] [extra BOUT++ options]` writes to `runs/CASE/` (overwritten) and
prints the wall time and the CVODE summary. The two cases differ only in
`solver:cvode_precon_method = user`; everything else is in `BOUT.inp`. Both use
`use_petsc_operator = true`, so the right-hand side and the preconditioner matrix
use the same (SOM) conduction operator. With the default
`use_petsc_operator = false` the preconditioner does not match the RHS and gives
no speed-up.

Inner solver options go in `[petsc]` with the prefix `pardiv_` (default here:
`gmres` + `bjacobi`), or on the command line, e.g. `petsc:pardiv_pc_type=hypre`.

## Expected results

Measured 2026-12-15 on a laptop (8 ranks, Release), BOUT-dev `larstha-main`
(5c936a31c), Hermes-3 1374fb88 (upstream, unchanged):

| case | steps | Newton its | linear its | precon calls | nonlin. fails | wall |
|---|---|---|---|---|---|---|
| A (no precon) | 1018 | 1800 | 8653 | 0 | 383 | 378 s |
| C (fci, bjacobi) | 154 | 172 | 302 | 463 | 0 | 245 s |

The preconditioner removes most of the stiffness (6.6× fewer steps, 29× fewer
linear iterations), but each call is expensive: M is re-assembled from scratch on
every call (926 assemblies = 463 calls × 2 species). PETSc profile of C (max over
ranks, events overlap; total 243 s):

| event | count | time |
|---|---|---|
| KSPSolve (inner solve, ~67 bjacobi its each) | 926 | 79 s |
| PCSetUp (ILU) | 1852 | 9 s |
| MatMatMultSym + MatMatMultNum (assembly) | 4672 | 77 s |
| MatAXPY (assembly) | 2792 | 56 s |
| MatAssemblyBegin + MatAssemblyEnd | 27115 | 60 s |

So roughly 60 % of the time goes into building M (the `PetscOperator` algebra
allocates new matrices on every `*` and `+`). For comparison, an implementation
with values-only re-assembly and `(t, γ)` caching ran case C in 70 s on the same
machine with the same iteration counts.

## Known issues

- With unchanged upstream Hermes-3, case C reports exit code 1 at the very end
  ("Instances of PetscLib still exist", then MPI calls after `MPI_Finalize`).
  The run and its output are complete. Cause: `EvolvePressure::precon` keeps the
  inverter in a function-local `static`, which is destroyed only after BOUT++ has
  finalised PETSc and MPI. Making it a member of `EvolvePressure` (one per species)
  avoids it and gives identical results.
- The debug `printf`s in `larstha-main` print a few lines per rank.
- `create_grid.py` reproduces the grid exactly, except for uninitialised values of
  `dagp_fv_volume` in the two outermost x guard cells (written by zoidberg); they do
  not affect the run.
