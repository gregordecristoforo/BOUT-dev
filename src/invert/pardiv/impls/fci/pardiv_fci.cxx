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
    : InvertParDiv(opt, location, mesh_in)
    , ops(localmesh)
      // Grad±, Div±, Interp± with Neumann virtual cells built in [notes §3.4, §3.7]
      // TODO: Neumann chosen, not validated against sheath BCs [notes §3.7]
      // Ben Dudson mentioned in BOUT++ meeting that Neumann BCs should be sufficient
    , parallel(ops.getParallel())
{
  if (!localmesh->isFci()) {
      throw BoutException("Mesh is not FCI");
  }

  A = withParallelSlices(Field3D(1.0, localmesh));
  B = withParallelSlices(Field3D(0.0, localmesh));

  // Row masks m_int, m_virt, m_xb = 1 - m_int - m_virt [notes §3.7.2, §4.4]
  const auto& mapping = ops.cellMapping();
  m_int = PetscCellVector(mapping);
  PetscCellVector m_virt(mapping);
  // Not necessary to set to zeroes, they are defined to be zero-initialized?
  //BOUT_DO_PETSC(VecSet(m_int.raw(), 0.0));
  //BOUT_DO_PETSC(VecSet(m_virt.raw(), 0.0));

  // These look abstract but are layout-specific.

  // In the following, "row" is some kind of a misnomer (probably not, but looks that way).  It is
  // the zero-based index into the local data block (x) of the cell that is being addressed by the
  // 3d index.  The misnomer comes from the map*() methods, which calls it "row", for reasons that
  // are not understood.
  //
  // That neatly explains everything for m_virt.  But what about m_int?
  //
  // For m_int, the indices provided by mapOwnedInteriorCells are *global* hence we subtract the
  // rowStart, which is the value with which row starts (see that function).  It would have been
  // cleaner to provide mapLocalInteriorCells.

  PetscScalar* x{nullptr};
  BOUT_DO_PETSC(VecGetArray(m_int.raw(), &x));
  mapping->mapOwnedInteriorCells(
      [&](PetscInt row, Ind3D, int) { x[row - mapping->rowStart()] = 1.0; });
  BOUT_DO_PETSC(VecRestoreArray(m_int.raw(), &x));

  m_int_diag = PetscCellOperator::diagonal(mapping, m_int);

  BOUT_DO_PETSC(VecGetArray(m_virt.raw(), &x));
  mapping->mapLocalYup([&](PetscInt row, Ind3D) { x[row] = 1.0; });
  mapping->mapLocalYdown([&](PetscInt row, Ind3D) { x[row] = 1.0; });
  BOUT_DO_PETSC(VecRestoreArray(m_virt.raw(), &x));

  PetscCellVector ones(mapping);
  BOUT_DO_PETSC(VecSet(ones.raw(), 1.0));

  const auto m_xb = ones - m_int - m_virt;

  // Virtual cells: x_virt - x_interior = 0 (Neumann) [notes §3.7.1]
  // x-boundary cells: identity, RHS 0.
  // TODO: revisit; test Neumann x-boundary rows (x_b - x_int = 0) as well
  const auto I = PetscCellOperator::diagonal(mapping, ones);
  const auto S = makeNeumannOperator(mapping, BoundaryDirection::Both);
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
Field3D InvertParDivFci::withParallelSlices(const Field3D& f) const {
  Field3D result = copy(f); // own data, so we don't modify the caller's field
  localmesh->communicate(result);
  result.applyParallelBoundary("parallel_neumann_o1");
  return result;
}

// M_int = diag(A) + ½[Div− diag(Interp+ B) Grad+ + Div+ diag(Interp− B) Grad−]
// [notes §3.5 step 8, §4.3]
PetscCellOperator InvertParDivFci::assembleInterior() const {
  const auto& p = parallel;

  // B on the forward / backward field-line segments, as diagonal matrices
  // [notes §3.5 step 5]
  const auto B_plus = ops.diagonal(p.Interp_plus(B));
  const auto B_minus = ops.diagonal(p.Interp_minus(B));

  // Div_par(B Grad_par), averaged over the two sides (as in Div_par_K_Grad_par)
  // [notes §3.5 steps 6-7]
  auto L = (p.Div_minus * B_plus * p.Grad_plus + p.Div_plus * B_minus * p.Grad_minus)
           * 0.5;

  return ops.diagonal(A) + L;
}

PetscCellOperator InvertParDivFci::assemble() const {
    return m_int_diag * assembleInterior() + boundary_rows;
}

Field3D InvertParDivFci::solve(const Field3D& v) {
  // Reassemble only after setCoefA/B; otherwise reuse M and the KSP/PC [notes §4.8]
  // TODO: revisit: Hermes-3 calls setCoefA/B on every precon call (gamma changes),
  //       so this only helps once it caches on (t, gamma). Also consider reusing
  //       the sparsity pattern and updating values in place (plan §3.6).
  if (dirty) {
    M = assemble();
    BOUT_DO_PETSC(KSPSetOperators(ksp, M.raw(), M.raw()));
    dirty = false;
  }

  // b = diag(m_int) v: 0 on x-boundary and virtual rows [notes §4.6]
  const auto& mapping = ops.cellMapping();
  const auto b = PetscCellVector::pointwiseMultiply(
      m_int, makePetscCellVector(mapping, withParallelSlices(v)));

  PetscCellVector x(mapping);
  BOUT_DO_PETSC(KSPSolve(ksp, b.raw(), x.raw()));

  KSPConvergedReason reason{};
  BOUT_DO_PETSC(KSPGetConvergedReason(ksp, &reason));
  if (reason <= 0) {
    throw BoutException("InvertParDivFci: KSP did not converge (reason {:d})",
                        static_cast<int>(reason));
  }

  // Drop virtual-cell values [notes §4.7]
  Field3D result = toField3D(x, v);
  result.clearParallelSlices();
  return result;
}

#endif // BOUT_USE_METRIC_3D and BOUT_HAS_PETSC
