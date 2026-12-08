/************************************************************************
 *
 * FCI backend for InvertParDiv, see pardiv_fci.hxx.
 *
 * Derivation and notation: https://md.sigma2.no/tk9wifEUQXeUvgg177gIvQ?view
 * cited below as [notes §N].
 *
 **************************************************************************
 * Copyright 2010 - 2022 BOUT++ contributors
 *
 * Contact: Ben Dudson, dudson2@llnl.gov
 *
 * This file is part of BOUT++.
 *
 * BOUT++ is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * BOUT++ is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with BOUT++.  If not, see <http://www.gnu.org/licenses/>.
 *
 ************************************************************************/

#include "pardiv_fci.hxx"
#include "bout/build_defines.hxx"

#if BOUT_USE_METRIC_3D and BOUT_HAS_PETSC

#include <bout/boutexception.hxx>
#include <bout/constants.hxx>
#include <bout/cyclic_reduction.hxx>
#include <bout/derivs.hxx>
#include <bout/fft.hxx>
#include <bout/globals.hxx>
#include <bout/surfaceiter.hxx>
#include <bout/utils.hxx>

#include <cmath>

InvertParDivFci::InvertParDivFci(Options* opt, CELL_LOC location, Mesh* mesh_in)
    : InvertParDiv(opt, location, mesh_in), ops(localmesh),
      // Grad±, Div±, Interp± with Neumann virtual cells built in [notes §3.4, §3.7]
      // TODO: Neumann chosen, not validated against sheath BCs [notes §3.7]
      // Ben Dudson mentioned in BOUT++ meeting that Neuamann BCs should be sufficient
      parallel(ops.getParallel()) {
    if (!localmesh->isFci()) {
        throw BoutException("Mesh is not FCI");
    }

  A = withParallelSlices(Field3D(1.0, localmesh));
  B = withParallelSlices(Field3D(0.0, localmesh));

  // Row masks m_int, m_virt, m_xb = 1 - m_int - m_virt [notes §3.7.2, §4.4]
  //   m_int_i  = 1 if i is an interior cell,              else 0
  //   m_virt_i = 1 if i is a virtual (yup/ydown) cell,    else 0
  //   m_xb_i   = 1 - m_int_i - m_virt_i  (x-boundary cells)
  const auto& mapping = ops.cellMapping();
  m_int = PetscCellVector(mapping);
  PetscCellVector m_virt(mapping);
  PetscCellVector ones(mapping);
  BOUT_DO_PETSC(VecSet(m_int.raw(), 0.0));
  BOUT_DO_PETSC(VecSet(m_virt.raw(), 0.0));
  BOUT_DO_PETSC(VecSet(ones.raw(), 1.0));

  PetscScalar* x{nullptr};
  BOUT_DO_PETSC(VecGetArray(m_int.raw(), &x));
  mapping->mapOwnedInteriorCells(
      [&](PetscInt row, Ind3D, int) { x[row - mapping->rowStart()] = 1.0; });
  BOUT_DO_PETSC(VecRestoreArray(m_int.raw(), &x));

  BOUT_DO_PETSC(VecGetArray(m_virt.raw(), &x));
  mapping->mapLocalYup([&](PetscInt row, Ind3D) { x[row] = 1.0; });
  mapping->mapLocalYdown([&](PetscInt row, Ind3D) { x[row] = 1.0; });
  BOUT_DO_PETSC(VecRestoreArray(m_virt.raw(), &x));

  const auto m_xb = ones - m_int - m_virt;

  // Virtual cells: x_virt - x_interior = 0 (Neumann) [notes §3.7.1]
  // x-boundary cells: identity, RHS 0.
  // TODO: revisit; test Neumann x-boundary rows (x_b - x_int = 0) as well
  //
  //   (S x)_i = x_i               for interior and x-boundary rows i
  //   (S x)_k = x_{int(k)}        for virtual rows k, int(k) = adjacent interior cell
  //
  //   boundary_rows = diag(m_virt) (I - S) + diag(m_xb)
  //
  // i.e. row by row (interior rows are zero here, filled by D_int M_int in assemble()):
  //   virtual cell k:     x_k - x_{int(k)} = 0
  //   x-boundary cell i:  x_i              = b_i  (= 0, see solve())
  //
  //   D_int = diag(m_int)
  const auto I = PetscCellOperator::diagonal(mapping, ones);
  const auto S = makeNeumannOperator(mapping, BoundaryDirection::Both);
  D_int = PetscCellOperator::diagonal(mapping, m_int);
  boundary_rows = PetscCellOperator::diagonal(mapping, m_virt) * (I - S)
                  + PetscCellOperator::diagonal(mapping, m_xb);

  // KSP with options prefix -pardiv_ [notes §4.7]
  BOUT_DO_PETSC(KSPCreate(BoutComm::get(), &ksp));
  BOUT_DO_PETSC(KSPSetOptionsPrefix(ksp, "pardiv_"));
  BOUT_DO_PETSC(KSPSetFromOptions(ksp));
}

InvertParDivFci::~InvertParDivFci() {
  if (ksp != nullptr) {
    KSPDestroy(&ksp);
  }
}

// Coefficients need values on virtual cells for Interp±: Neumann copy [notes §4.2]
//   f_k = f_{int(k)}   for every virtual cell k (yup/ydown parallel slices)
Field3D InvertParDivFci::withParallelSlices(const Field3D& f) const {
  Field3D result = copy(f); // own data, so we don't modify the caller's field
  localmesh->communicate(result);
  result.applyParallelBoundary("parallel_neumann_o1");
  return result;
}

// M_int = diag(A) + ½[Div− diag(Interp+ B) Grad+ + Div+ diag(Interp− B) Grad−]
// [notes §3.5 step 8, §4.3]
//
// Operators from PetscOperators::Parallel [notes §3.2-3.4]:
//   Interp+ = ½(F + I+),                     Interp− = ½(Bk + I−)        (L± ← C)
//   Grad+   = diag(1/dl+) (F − I+),          Grad−   = diag(1/dl−) (I− − Bk)
//   Div−    = −diag(1/dV) Grad+ᵀ diag(dV_leg+)                          (C ← L+)
//   Div+    = −diag(1/dV) Grad−ᵀ diag(dV_leg−)                          (C ← L−)
// with dl± = Interp±(dl), dV_leg± = Interp±(dV) w±, dl = dy √g_22, dV = J dx dy dz.
//
// Continuous equation discretised here: A x + ∇∥·(B ∇∥x)
PetscCellOperator InvertParDivFci::assembleInterior() const {
  const auto& p = parallel;

  // B on the forward / backward field-line segments, as diagonal matrices
  // [notes §3.5 step 5]
  //   B+ = diag(Interp+ B) = diag(½(B(forward end) + B(cell)))   on L+
  //   B− = diag(Interp− B) = diag(½(B(backward end) + B(cell)))  on L−
  const auto B_plus = ops.diagonal(p.Interp_plus(B));
  const auto B_minus = ops.diagonal(p.Interp_minus(B));

  // Div_par(B Grad_par), averaged over the two sides (as in Div_par_K_Grad_par)
  // [notes §3.5 steps 6-7]
  //   fluxes on legs:  q+ = B+ Grad+ x,   q− = B− Grad− x
  //   L x = ½ [ Div− q+ + Div+ q− ]
  //       = ½ [ Div− diag(Interp+ B) Grad+ + Div+ diag(Interp− B) Grad− ] x
  //       ≈ ∇∥·(B ∇∥x)
  auto L = (p.Div_minus * B_plus * p.Grad_plus + p.Div_plus * B_minus * p.Grad_minus)
           * 0.5;

  //   M_int = diag(A) + L
  return ops.diagonal(A) + L;
}

Field3D InvertParDivFci::solve(const Field3D& f) {
  // Reassemble only after setCoefA/B; otherwise reuse M and the KSP/PC [notes §4.8]
  // TODO: revisit: Hermes-3 calls setCoefA/B on every precon call (gamma changes),
  //       so this only helps once it caches on (t, gamma). Also consider reusing
  //       the sparsity pattern and updating values in place (plan §3.6).
  //   M = diag(m_int) M_int + diag(m_virt) (I − S) + diag(m_xb)    [notes §4.5]
  //     = D_int * assembleInterior() + boundary_rows
  if (dirty) {
    M = assemble();
    BOUT_DO_PETSC(KSPSetOperators(ksp, M.raw(), M.raw()));
    dirty = false;
  }

  // b = diag(m_int) v: 0 on x-boundary and virtual rows [notes §4.6]
  //   b_i = v_i (interior),  b_k = 0 (virtual),  b_i = 0 (x-boundary)
  const auto& mapping = ops.cellMapping();
  const auto b = PetscCellVector::pointwiseMultiply(
      m_int, makePetscCellVector(mapping, withParallelSlices(f)));

  // Solve M x = b, i.e. row by row:
  //   interior cell i:    (diag(A) x + ½[Div− diag(Interp+ B) Grad+
  //                                     + Div+ diag(Interp− B) Grad−] x)_i = v_i
  //   virtual cell k:     x_k − x_{int(k)} = 0
  //   x-boundary cell i:  x_i              = 0
  PetscCellVector x(mapping);
  BOUT_DO_PETSC(KSPSolve(ksp, b.raw(), x.raw()));

  KSPConvergedReason reason{};
  BOUT_DO_PETSC(KSPGetConvergedReason(ksp, &reason));
  if (reason <= 0) {
    throw BoutException("InvertParDivFci: KSP did not converge (reason {:d})",
                        static_cast<int>(reason));
  }

  // Drop virtual-cell values [notes §4.7]
  Field3D result = toField3D(x, f);
  result.clearParallelSlices();
  return result;
}

#endif // BOUT_USE_METRIC_3D and BOUT_HAS_PETSC
