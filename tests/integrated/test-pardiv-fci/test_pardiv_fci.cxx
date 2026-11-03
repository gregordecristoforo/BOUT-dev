// Test of the 'fci' InvertParDiv backend
//
// For a test function f, coefficients A and B, construct
//
//   r = A f + Div_par(B Grad_par(f))
//
// with PetscOperators::Parallel::Div_par_K_Grad_par (the same SOM discretisation
// the backend assembles), then check that solve(r) recovers f.
// The maximum errors are written to the output file and checked by the Python test.

#include "bout/bout.hxx"
#include "bout/field3d.hxx"
#include "bout/field_factory.hxx"
#include "bout/globals.hxx"
#include "bout/invert_pardiv.hxx"
#include "bout/options.hxx"
#include "bout/options_io.hxx"
#include "bout/petsc_operators.hxx"
#include "bout/region.hxx"

#include <cmath>

namespace {
/// Copy of f with parallel slices set by a Neumann boundary condition
Field3D neumannSlices(const Field3D& f) {
  Field3D result = copy(f);
  result.clearParallelSlices();
  result.splitParallelSlices();
  result.yup() = 0.0;
  result.ydown() = 0.0;
  result.applyParallelBoundary("parallel_neumann_o1");
  return result;
}

/// Maximum of |a - b| over all cells of the PETSc cell space (interior and
/// x-boundary), on all processors
BoutReal maxError(const PetscCellMapping& mapping, const Field3D& a, const Field3D& b) {
  BoutReal local{0.0};
  mapping.mapLocalField([&](PetscInt, const Ind3D& i) {
    local = std::max(local, std::abs(a[i] - b[i]));
  });
  BoutReal global{0.0};
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, BoutComm::get());
  return global;
}

/// r = A f + Div_par(B Grad_par(f)) in the interior, r = f on x-boundary cells
Field3D makeRHS(const PetscOperators::Parallel& par, const Field3D& A, const Field3D& B,
                const Field3D& f) {
  const Field3D div = par.Div_par_K_Grad_par(neumannSlices(B), neumannSlices(f));
  Field3D r = copy(f);
  BOUT_FOR(i, r.getRegion("RGN_NOBNDRY")) { r[i] = A[i] * f[i] + div[i]; }
  return r;
}
} // namespace

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);

  {
    Mesh* mesh = bout::globals::mesh;
    const PetscOperators ops(mesh);
    const auto par = ops.getParallel();
    const auto& mapping = *ops.getCellMapping();

    auto& opt = Options::root();
    const Field3D A = FieldFactory::get()->create3D(opt["test"]["A"], &opt, mesh);
    const Field3D B = FieldFactory::get()->create3D(opt["test"]["B"], &opt, mesh);
    const Field3D f = FieldFactory::get()->create3D(opt["test"]["f"], &opt, mesh);

    Options dump;

    // Field -> PETSc vector -> field, including parallel slices
    {
      const Field3D fn = neumannSlices(f);
      const Field3D back = toField3D(makePetscCellVector(ops.getCellMapping(), fn), fn);
      BoutReal err = maxError(mapping, fn, back);
      BoutReal local{0.0};
      mapping.mapLocalYup([&](PetscInt, const Ind3D& i) {
        local = std::max(local, std::abs(fn.yup()[i] - back.yup()[i]));
      });
      mapping.mapLocalYdown([&](PetscInt, const Ind3D& i) {
        local = std::max(local, std::abs(fn.ydown()[i] - back.ydown()[i]));
      });
      BoutReal slices{0.0};
      MPI_Allreduce(&local, &slices, 1, MPI_DOUBLE, MPI_MAX, BoutComm::get());
      dump["err_roundtrip"] = std::max(err, slices);
    }

    const Field3D r = makeRHS(par, A, B, f);

    // Solve with several KSP/PC combinations
    for (const auto* name : {"lu", "gmres_bjacobi", "hypre", "cg_hypre"}) {
      auto inv = InvertParDiv::create(&opt[std::string("pardiv_") + name]);
      inv->setCoefA(A);
      inv->setCoefB(B);
      dump[std::string("err_") + name] = maxError(mapping, inv->solve(r), f);
    }

    // Identity: A = 1, B = 0
    {
      auto inv = InvertParDiv::create(&opt["pardiv_lu"]);
      inv->setCoefA(1.0);
      inv->setCoefB(0.0);
      dump["err_identity"] = maxError(mapping, inv->solve(f), f);
    }

    // Re-assembly with new coefficients reuses the matrices of the first assembly
    {
      auto inv = InvertParDiv::create(&opt["pardiv_lu"]);
      inv->setCoefA(1.0);
      inv->setCoefB(-1.0);
      inv->solve(f);

      const Field3D A2 = 2.0 * A;
      const Field3D B2 = 10.0 * B;
      inv->setCoefA(A2);
      inv->setCoefB(B2);
      dump["err_reassemble"] = maxError(mapping, inv->solve(makeRHS(par, A2, B2, f)), f);
    }

    // Initial guess
    {
      auto inv = InvertParDiv::create(&opt["pardiv_gmres_bjacobi"]);
      inv->setCoefA(A);
      inv->setCoefB(B);
      dump["err_initial_guess"] = maxError(mapping, inv->solve(r, 0.9 * f), f);
    }

    // Default options in [pardiv]
    {
      auto inv = InvertParDiv::create();
      inv->setCoefA(A);
      inv->setCoefB(B);
      const Field3D x = inv->solve(r);
      dump["err_default"] = maxError(mapping, x, f);
    }

    bout::writeDefaultOutputFile(dump);
  }

  BoutFinalise();
  return 0;
}
