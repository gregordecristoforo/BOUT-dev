/************************************************************************
 * Inversion of parallel divergence  A + Div_par( B * Grad_par ) on FCI meshes
 *
 * See pardiv_fci.hxx for the operator and the boundary rows.
 *
 * Assembly is split into two parts:
 *
 *   setup()    once: boundary rows, ½ diag(m_int) Div±, and the sparsity
 *              pattern of M from symbolic products
 *   assemble() whenever A or B changed: only matrix values are updated
 *
 *     diag(b+) Grad+           MatCopy + MatDiagonalScale
 *     ½ Div− diag(b+) Grad+    MatMatMult with MAT_REUSE_MATRIX
 *     M = boundary + flux+ + flux− + diag(m_int A)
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

#include "pardiv_fci.hxx"
#include "bout/build_defines.hxx"

#if BOUT_USE_METRIC_3D and BOUT_HAS_PETSC

#include <bout/boutexception.hxx>
#include <bout/globals.hxx>
#include <bout/output.hxx>
#include <bout/region.hxx>

namespace {
// PETSc log events, shown with -log_view
PetscLogEvent event_assemble{-1};
PetscLogEvent event_solve{-1};

void registerLogEvents() {
  if (event_assemble < 0) {
    BOUT_DO_PETSC(PetscLogEventRegister("ParDivFciAssemble", 0, &event_assemble));
    BOUT_DO_PETSC(PetscLogEventRegister("ParDivFciSolve", 0, &event_solve));
  }
}
} // namespace

InvertParDivFci::InvertParDivFci(Options* opt, CELL_LOC location, Mesh* mesh_in)
    : InvertParDiv(opt, location, mesh_in),
      lib(opt == nullptr ? &(Options::root()["pardiv"]) : opt) {
  if (!localmesh->isFci()) {
    throw BoutException("InvertParDiv type 'fci' requires an FCI mesh");
  }
  registerLogEvents();

  A = Field3D{1.0, localmesh};
  B = Field3D{0.0, localmesh};

  // Discrete operators from the grid file (Grad±, Div±, Interp±, ...)
  ops = PetscOperators::getShared(localmesh);
  par = &ops->parallel();

  setup();

  // Default: GMRES + block Jacobi (works in serial and parallel).
  // Override in the input file, e.g. [pardiv:petsc] ksp_type = preonly, pc_type = lu
  BOUT_DO_PETSC(KSPCreate(BoutComm::get(), &ksp));
  BOUT_DO_PETSC(KSPSetType(ksp, KSPGMRES));
  PC pc;
  BOUT_DO_PETSC(KSPGetPC(ksp, &pc));
  BOUT_DO_PETSC(PCSetType(pc, PCBJACOBI));
  lib.setOptionsFromInputFile(ksp);
}

InvertParDivFci::~InvertParDivFci() {
  if (n_solve > 0) {
    output_info.write("InvertParDivFci: {:d} assemblies, {:d} solves, {:d} KSP "
                      "iterations ({:.1f} per solve), {:d} at iteration limit\n",
                      n_assemble, n_solve, n_iterations,
                      static_cast<double>(n_iterations) / n_solve, n_max_its);
  }
  if (ksp != nullptr) {
    KSPDestroy(&ksp);
  }
}

Field3D InvertParDivFci::withSlices(const Field3D& f, BoutReal virt) const {
  Field3D result = f;
  result.clearParallelSlices();
  result.splitParallelSlices();
  result.yup() = virt;
  result.ydown() = virt;
  return result;
}

void InvertParDivFci::setup() {
  const auto& mapping = ops->getCellMapping();

  // Row masks (0/1 on cell space C)
  Field3D int_main{0.0, localmesh};
  BOUT_FOR(i, int_main.getRegion("RGN_NOBNDRY")) { int_main[i] = 1.0; }

  const Field3D m_int = withSlices(int_main, 0.0);                 // interior cells
  const Field3D m_xb = withSlices(1.0 - int_main, 0.0);            // x-boundary cells
  const Field3D m_virt = withSlices(Field3D{0.0, localmesh}, 1.0); // virtual cells
  const auto I = ops->diagonal(withSlices(Field3D{1.0, localmesh}, 1.0));

  // N: identity on interior and x-boundary rows,
  //    (N x)_virt = x_interior on virtual rows
  const auto neumann = makeNeumannOperator(mapping, BoundaryDirection::Both);

  // diag(m_virt) (I − N) + diag(m_xb)
  boundary.emplace(ops->diagonal(m_virt) * (I - neumann) + ops->diagonal(m_xb));

  // Only interior rows of the divergence are used
  const auto half_m_int = ops->diagonal(withSlices(0.5 * int_main, 0.0));
  half_div_minus.emplace(half_m_int * par->Div_minus);
  half_div_plus.emplace(half_m_int * par->Div_plus);
  interior_mask.emplace(makePetscCellVector(mapping, m_int));

  // Symbolic products; the values are set in assemble()
  BOUT_DO_PETSC(
      MatDuplicate(par->Grad_plus.raw(), MAT_COPY_VALUES, grad_plus_scaled.get()));
  BOUT_DO_PETSC(
      MatDuplicate(par->Grad_minus.raw(), MAT_COPY_VALUES, grad_minus_scaled.get()));
  BOUT_DO_PETSC(MatMatMult(half_div_minus->raw(), *grad_plus_scaled, MAT_INITIAL_MATRIX,
                           PETSC_DETERMINE, flux_plus.get()));
  BOUT_DO_PETSC(MatMatMult(half_div_plus->raw(), *grad_minus_scaled, MAT_INITIAL_MATRIX,
                           PETSC_DETERMINE, flux_minus.get()));

  // Sparsity pattern of M: union of all terms, including the full diagonal
  BOUT_DO_PETSC(MatDuplicate(*flux_plus, MAT_COPY_VALUES, M.get()));
  BOUT_DO_PETSC(MatAXPY(*M, 1.0, *flux_minus, DIFFERENT_NONZERO_PATTERN));
  BOUT_DO_PETSC(MatAXPY(*M, 1.0, boundary->raw(), DIFFERENT_NONZERO_PATTERN));
  BOUT_DO_PETSC(MatAXPY(*M, 1.0, I.raw(), DIFFERENT_NONZERO_PATTERN));
  // Any later change of the pattern is a bug
  BOUT_DO_PETSC(MatSetOption(*M, MAT_NEW_NONZERO_LOCATION_ERR, PETSC_TRUE));
}

void InvertParDivFci::assemble() {
  BOUT_DO_PETSC(PetscLogEventBegin(event_assemble, 0, 0, 0, 0));
  const auto& mapping = ops->getCellMapping();

  // B on virtual cells: Neumann copy of the adjacent interior cell, needed for Interp±(B)
  Field3D B_c = withSlices(B, 0.0);
  B_c.applyParallelBoundary("parallel_neumann_o1");

  // diag(b±) Grad±
  const auto b_plus = par->Interp_plus(B_c);
  const auto b_minus = par->Interp_minus(B_c);
  BOUT_DO_PETSC(MatCopy(par->Grad_plus.raw(), *grad_plus_scaled, SAME_NONZERO_PATTERN));
  BOUT_DO_PETSC(MatCopy(par->Grad_minus.raw(), *grad_minus_scaled, SAME_NONZERO_PATTERN));
  BOUT_DO_PETSC(MatDiagonalScale(*grad_plus_scaled, b_plus.raw(), nullptr));
  BOUT_DO_PETSC(MatDiagonalScale(*grad_minus_scaled, b_minus.raw(), nullptr));

  // ½ diag(m_int) Div∓ diag(b±) Grad±
  BOUT_DO_PETSC(MatMatMult(half_div_minus->raw(), *grad_plus_scaled, MAT_REUSE_MATRIX,
                           PETSC_DETERMINE, flux_plus.get()));
  BOUT_DO_PETSC(MatMatMult(half_div_plus->raw(), *grad_minus_scaled, MAT_REUSE_MATRIX,
                           PETSC_DETERMINE, flux_minus.get()));

  // M = boundary + flux+ + flux− + diag(m_int A)
  BOUT_DO_PETSC(MatZeroEntries(*M));
  BOUT_DO_PETSC(MatAXPY(*M, 1.0, boundary->raw(), SUBSET_NONZERO_PATTERN));
  BOUT_DO_PETSC(MatAXPY(*M, 1.0, *flux_plus, SUBSET_NONZERO_PATTERN));
  BOUT_DO_PETSC(MatAXPY(*M, 1.0, *flux_minus, SUBSET_NONZERO_PATTERN));

  auto a = makePetscCellVector(mapping, withSlices(A, 0.0));
  BOUT_DO_PETSC(VecPointwiseMult(a.raw(), a.raw(), interior_mask->raw()));
  BOUT_DO_PETSC(MatDiagonalSet(*M, a.raw(), ADD_VALUES));

  BOUT_DO_PETSC(KSPSetOperators(ksp, *M, *M));
  ++n_assemble;
  BOUT_DO_PETSC(PetscLogEventEnd(event_assemble, 0, 0, 0, 0));
}

Field3D InvertParDivFci::solveImpl(const Field3D& f, const Field3D* start) {
  ASSERT1(localmesh == f.getMesh());
  ASSERT1(location == f.getLocation());

  if (dirty) {
    assemble();
    dirty = false;
  }

  BOUT_DO_PETSC(PetscLogEventBegin(event_solve, 0, 0, 0, 0));
  const auto& mapping = ops->getCellMapping();

  // b = f on interior and x-boundary cells, 0 on virtual cells
  const auto b = makePetscCellVector(mapping, withSlices(f, 0.0));

  std::optional<PetscCellVector> x;
  if (start != nullptr) {
    Field3D guess = withSlices(*start, 0.0);
    guess.applyParallelBoundary("parallel_neumann_o1");
    x.emplace(makePetscCellVector(mapping, guess));
    BOUT_DO_PETSC(KSPSetInitialGuessNonzero(ksp, PETSC_TRUE));
  } else {
    x.emplace(mapping);
    BOUT_DO_PETSC(KSPSetInitialGuessNonzero(ksp, PETSC_FALSE));
  }

  BOUT_DO_PETSC(KSPSolve(ksp, b.raw(), x->raw()));

  KSPConvergedReason reason;
  BOUT_DO_PETSC(KSPGetConvergedReason(ksp, &reason));
  PetscInt its{0};
  BOUT_DO_PETSC(KSPGetIterationNumber(ksp, &its));
  ++n_solve;
  n_iterations += its;
  if (reason == KSP_DIVERGED_ITS) {
    // Acceptable when the KSP is used with a fixed number of iterations
    ++n_max_its;
  } else if (reason < 0) {
    throw BoutException("InvertParDivFci: KSP diverged, reason {:s} ({:d})",
                        KSPConvergedReasons[reason], static_cast<int>(reason));
  }

  // Back to a Field3D. Cells outside the cell space (e.g. y guard cells) keep
  // the values of f; virtual-cell values are dropped
  Field3D result = copy(f);
  result.clearParallelSlices();
  const PetscScalar* values{nullptr};
  BOUT_DO_PETSC(VecGetArrayRead(x->raw(), &values));
  mapping->mapLocalField([&](PetscInt row, const Ind3D& i) { result[i] = values[row]; });
  BOUT_DO_PETSC(VecRestoreArrayRead(x->raw(), &values));

  BOUT_DO_PETSC(PetscLogEventEnd(event_solve, 0, 0, 0, 0));
  return result;
}

#endif // BOUT_USE_METRIC_3D and BOUT_HAS_PETSC
