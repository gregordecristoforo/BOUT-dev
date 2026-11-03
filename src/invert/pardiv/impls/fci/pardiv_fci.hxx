/************************************************************************
 * Inversion of parallel divergence  A + Div_par( B * Grad_par ) on FCI meshes
 *
 * Assembles the operator from the Support Operator Method (SOM) matrices
 * provided by PetscOperators, and solves it with a PETSc KSP:
 *
 *   M = diag(A) + ½ [ Div− diag(Interp+ B) Grad+ + Div+ diag(Interp− B) Grad− ]
 *
 * on evolving interior cells. The remaining rows of the cell space are
 *   - x-boundary cells:       identity, x = f
 *   - parallel virtual cells: Neumann, x_virtual − x_interior = 0
 *
 * The coefficients may be fully 3D. Changing the coefficients only changes
 * the values of M, not its sparsity pattern, so re-assembly reuses all
 * allocated matrices.
 *
 * Options in the [pardiv] section (or the section passed to create()):
 *   - type = fci
 *   - petsc:...   options passed to the KSP, e.g. petsc:ksp_type = preonly,
 *                 petsc:pc_type = lu. Default is GMRES + block Jacobi.
 *
 * Known issues:
 * ------------
 *
 * - Requires a grid with PetscOperators metadata (cell_number, leg weights, ...)
 * - Parallel boundary rows are always Neumann (no sheath/Robin rows)
 *
 **************************************************************************
 * Copyright 2010 - 2026 BOUT++ contributors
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

#ifndef INV_PARDIV_FCI_H
#define INV_PARDIV_FCI_H

#include "bout/build_defines.hxx"
#include "bout/invert_pardiv.hxx"

#if not BOUT_USE_METRIC_3D or not BOUT_HAS_PETSC

namespace {
RegisterUnavailableInvertParDiv registerinvertpardivfci{
    PARDIVFCI, "BOUT++ was configured without 3D metrics or PETSc"};
}

#else

#include <bout/globals.hxx>
#include <bout/petsc_interface.hxx>
#include <bout/petsc_operators.hxx>
#include <bout/petsclib.hxx>

#include <memory>
#include <optional>
#include <petscksp.h>

class InvertParDivFci : public InvertParDiv {
public:
  explicit InvertParDivFci(Options* opt, CELL_LOC location = CELL_CENTRE,
                           Mesh* mesh_in = bout::globals::mesh);
  ~InvertParDivFci() override;

  InvertParDivFci(const InvertParDivFci&) = delete;
  InvertParDivFci& operator=(const InvertParDivFci&) = delete;
  InvertParDivFci(InvertParDivFci&&) = delete;
  InvertParDivFci& operator=(InvertParDivFci&&) = delete;

  using InvertParDiv::solve;
  Field3D solve(const Field3D& f) override { return solveImpl(f, nullptr); }
  /// Use @p start as the initial guess of the KSP (ignored by preonly)
  Field3D solve(const Field3D& f, const Field3D& start) override {
    return solveImpl(f, &start);
  }

  using InvertParDiv::setCoefA;
  void setCoefA(const Field2D& f) override { setCoefA(Field3D(f)); }
  void setCoefA(const Field3D& f) override {
    ASSERT1(localmesh == f.getMesh());
    ASSERT1(location == f.getLocation());
    A = f;
    dirty = true;
  }

  using InvertParDiv::setCoefB;
  void setCoefB(const Field2D& f) override { setCoefB(Field3D(f)); }
  void setCoefB(const Field3D& f) override {
    ASSERT1(localmesh == f.getMesh());
    ASSERT1(location == f.getLocation());
    B = f;
    dirty = true;
  }

private:
  /// Build the coefficient-independent operators and the sparsity pattern of M
  void setup();
  /// Update the values of M from the current A and B
  void assemble();
  Field3D solveImpl(const Field3D& f, const Field3D* start);

  /// Copy of f with parallel slices: interior/x-boundary from f,
  /// virtual cells (yup/ydown) set to `virt`
  Field3D withSlices(const Field3D& f, BoutReal virt) const;

  PetscLib lib;                      ///< PETSc initialised for our lifetime
  std::shared_ptr<const PetscOperators> ops; ///< Shared with other users on the mesh
  const PetscOperators::Parallel* par{nullptr}; ///< Grad±, Div±, Interp±, owned by ops

  std::optional<PetscCellOperator> boundary;                ///< Rows outside the interior
  std::optional<PetscForwardToCellOperator> half_div_minus; ///< ½ diag(m_int) Div−
  std::optional<PetscBackwardToCellOperator> half_div_plus; ///< ½ diag(m_int) Div+
  std::optional<PetscCellVector> interior_mask; ///< 1 on interior cells, 0 elsewhere

  // Work matrices with fixed sparsity patterns
  bout::petsc::UniqueMat grad_plus_scaled{new Mat{nullptr}};  ///< diag(b+) Grad+
  bout::petsc::UniqueMat grad_minus_scaled{new Mat{nullptr}}; ///< diag(b−) Grad−
  bout::petsc::UniqueMat flux_plus{new Mat{nullptr}};  ///< ½ Div− diag(b+) Grad+
  bout::petsc::UniqueMat flux_minus{new Mat{nullptr}}; ///< ½ Div+ diag(b−) Grad−
  bout::petsc::UniqueMat M{new Mat{nullptr}};          ///< Assembled operator

  Field3D A, B;
  bool dirty = true; ///< Coefficients changed since last assembly
  KSP ksp{nullptr};

  // Statistics, printed when destroyed
  int n_assemble{0};
  int n_solve{0};
  long n_iterations{0};
  int n_max_its{0}; ///< Solves that stopped at the iteration limit
};

namespace {
RegisterInvertParDiv<InvertParDivFci> registerinvertpardivfci{PARDIVFCI};
}

#endif // not BOUT_USE_METRIC_3D or not BOUT_HAS_PETSC

#endif // INV_PARDIV_FCI_H
