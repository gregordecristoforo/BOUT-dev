// Tests of the fci InvertParDiv backend:
// 1. Interior operator [notes §4.3]:
//      M_int f == A f + PetscOperators::Parallel::Div_par_K_Grad_par(B, f)
//    on interior cells, for A = 0 and A != 0.
// 2. Round trip solve(M f) == f with LU, for f = 0 on x-boundary cells
//    (x-boundary rows have RHS 0) [notes §4.5-4.7].

#include "bout/bout.hxx"
#include "bout/boutexception.hxx"
#include "bout/field_factory.hxx"
#include "bout/invert_pardiv.hxx"
#include "bout/petsc_operators.hxx"
#include "bout/petsclib.hxx"

#include "../../../src/invert/pardiv/impls/fci/pardiv_fci.hxx"

#include <algorithm>
#include <cmath>

namespace {
Field3D withSlices(const Field3D& f) {
  Field3D result = copy(f);
  bout::globals::mesh->communicate(result);
  result.applyParallelBoundary("parallel_neumann_o1");
  return result;
}

/// max |a - b| / max |b| over interior cells
BoutReal relError(const Field3D& a, const Field3D& b) {
  BoutReal diff = 0.0, scale = 0.0;
  BOUT_FOR_SERIAL(i, a.getRegion("RGN_NOBNDRY")) {
    diff = std::max(diff, std::abs(a[i] - b[i]));
    scale = std::max(scale, std::abs(b[i]));
  }
  return diff / scale;
}
} // namespace

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);
  {
    constexpr BoutReal tol = 1e-12;
    auto* factory = FieldFactory::get();

    // Direct solve for the round trip
    const PetscLib lib;
    BOUT_DO_PETSC(PetscOptionsSetValue(nullptr, "-pardiv_ksp_type", "preonly"));
    BOUT_DO_PETSC(PetscOptionsSetValue(nullptr, "-pardiv_pc_type", "lu"));

    auto inv = InvertParDiv::create(&Options::root()["pardiv"]);
    auto& fci = dynamic_cast<InvertParDivFci&>(*inv);

    const Field3D A = withSlices(factory->create3D("1 + 0.5*cos(z)"));
    const Field3D B = withSlices(factory->create3D("-(1 + 0.1*sin(z))"));
    const Field3D f = withSlices(factory->create3D("sin(y) + cos(z)"));

    const PetscOperators ops(bout::globals::mesh);
    const auto parallel = ops.getParallel();
    const Field3D div_k_grad = parallel.Div_par_K_Grad_par(B, f);

    fci.setCoefB(B);

    fci.setCoefA(0.0);
    const BoutReal err_a0 = relError(fci.applyInterior(f), div_k_grad);
    output.write("A = 0:  relative error {:e}\n", err_a0);

    fci.setCoefA(A);
    const BoutReal err_a = relError(fci.applyInterior(f), A * f + div_k_grad);
    output.write("A != 0: relative error {:e}\n", err_a);

    Field3D g = factory->create3D("sin(y) + cos(z)");
    BOUT_FOR(i, g.getRegion("RGN_XGUARDS")) { g[i] = 0.0; }
    const Field3D Mg = fci.apply(g);
    const Field3D x = fci.solve(Mg);
    const BoutReal err_rt = relError(x, g);
    const BoutReal res_rt = relError(fci.apply(x), Mg);
    output.write("Round trip: relative error {:e}, relative residual {:e}\n", err_rt,
                 res_rt);

    if (!(err_a0 < tol) or !(err_a < tol)) {
      throw BoutException("Interior operator check failed (tol {:e})", tol);
    }
    if (!(err_rt < tol)) {
      throw BoutException("Round trip check failed (tol {:e})", tol);
    }
  }
  BoutFinalise();
  return 0;
}
