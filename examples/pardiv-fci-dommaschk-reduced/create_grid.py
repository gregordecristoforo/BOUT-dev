#!/usr/bin/env python3
"""Reduced Dommaschk FCI grid with PetscOperators metadata

Based on hermes-3/examples/stellarator-3D/dommaschk-3D/create_grid.py, with
- the grid size as command-line arguments; the defaults give the reduced
  36 x 8 x 128 grid (production example: 68 x 8 x 512, i.e. -nx 64 -nz 512)
- zoidberg.weights.modify_maps, which adds the cell/leg numbers and weights
  needed by PetscOperators (use_petsc_operator = true, [pardiv] type = fci).
  The example script in Hermes-3 does not write them.

Needs zoidberg (e.g. source ~/git/BOUT-dev/bout-venv/bin/activate).
Takes about 3 minutes on one core.

Usage:
    python create_grid.py                 # writes dommaschk_36_8_128.fci.petsc.grid.nc
    python create_grid.py -nx 64 -nz 512  # full-size grid
"""

import argparse
from pathlib import Path

import numpy as np
import zoidberg
from zoidberg.fieldtracer import trace_poincare

parser = argparse.ArgumentParser()
parser.add_argument("-nx", type=int, default=32, help="Radial cells, without boundaries")
parser.add_argument("-ny", type=int, default=8, help="Poloidal planes per field period")
parser.add_argument("-nz", type=int, default=128, help="Poloidal cells")
parser.add_argument("-o", "--output", type=str, default="")
args = parser.parse_args()

C = np.zeros((6, 5, 4))
C[5, 2, 1] = -1.489
C[5, 2, 2] = -1.489

Btor = 1.5  # [T]
R0 = 2.0  # [m]
a1 = R0 + 0.08  # inner flux surface at the outboard midplane
a2 = R0 + 0.1  # outer flux surface
symmetry = 5
yperiod = 2.0 * np.pi / symmetry

nx = args.nx + 4
ny = args.ny
nz = args.nz

fn = args.output or f"dommaschk_{nx}_{ny}_{nz}.fci.petsc.grid.nc"
if Path(fn).exists():
    print(fn, "exists, not recreating")
    raise SystemExit(0)

field = zoidberg.field.DommaschkPotentials(C, R_0=R0, B_0=Btor)
y_grid = np.linspace(0.0, yperiod, ny, endpoint=False)


def surface(a):
    rz, _ = trace_poincare(field, a, 0.0, yperiod, y_slices=y_grid, revs=500, nplot=1, nover=20)
    lines = []
    for i in range(ny):
        line = zoidberg.rzline.line_from_points(rz[:, i, 0, 0], rz[:, i, 0, 1], spline_order=1)
        lines.append(line.equallySpaced(n=nz // 4))
    return lines


inner_lines = surface(a1)
outer_lines = surface(a2)

pol_grids = [
    zoidberg.poloidal_grid.grid_elliptic(
        inner_lines[i],
        outer_lines[i],
        nx,
        nz,
        restrict_size=2560,
        align=0,
        inner_ort=1,
        inner_maxmode=4,
        nx_inner=2,
        nx_outer=2,
    )
    for i in range(ny)
]

grid = zoidberg.grid.Grid(pol_grids, y_grid, yperiod, yperiodic=True)
maps = zoidberg.make_maps(grid, field, nslice=1)

# Bend the first and last evolved cells back into the domain (as in the Hermes-3 example).
# Also done here for the sub-sampled maps (*_xt_primes) used by modify_maps; this
# changes the boundary cells compared with the example grid (not yet reviewed).
for key in ["forward_xt_prime", "backward_xt_prime", "forward_xt_primes", "backward_xt_primes"]:
    maps[key][2, ...] = 2.0
    maps[key][-3, ...] = nx - 3

maps = zoidberg.weights.modify_maps(maps, partial_boundaries=True)

with zoidberg.zoidberg.MapWriter(fn) as mw:
    mw.add_grid_field(grid, field)
    mw.add_maps(maps)
    mw.add_dagp()
print("Wrote", fn)
