import subprocess
import sys

import pytest
from boutdata import collect
from boututils.run_wrapper import build_and_log, launch_safe

# Maximum error in the recovered solution for each case
TOLERANCES = {
    "err_roundtrip": 0.0,
    "err_lu": 1e-10,
    "err_gmres_bjacobi": 1e-8,
    "err_hypre": 1e-8,
    "err_cg_hypre": 1e-8,
    "err_identity": 1e-14,
    "err_reassemble": 1e-10,
    "err_initial_guess": 1e-8,
    "err_default": 1e-2,
}


@pytest.fixture(scope="module")
def executable():
    subprocess.check_call([sys.executable, "rotating-ellipse.py", "-o", "grid.fci.nc"])
    build_and_log("test_pardiv_fci")


@pytest.mark.parametrize("nproc", [1, 2])
def test_pardiv_fci(executable, nproc):
    launch_safe("./test_pardiv_fci", nproc=nproc, pipe=True)

    failures = []
    for name, tol in TOLERANCES.items():
        err = float(collect(name, path="data", info=False))
        print(f"nproc={nproc} {name}: {err:.3e} (tolerance {tol:.1e})")
        if not err <= tol:
            failures.append(f"{name} = {err:.3e} > {tol:.1e}")

    assert not failures, ", ".join(failures)
