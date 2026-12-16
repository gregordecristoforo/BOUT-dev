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
#include <unistd.h>

/* Internal notes

   Important facts about petsc vectors:

   - the name for an element of a vector is its "row", which is very confusing, but think column
     vectors a la Fortran and things make sense

   - vectors are split by petsc across multiple MPI ranks and so far as I can tell, one such portion
     of a vector is a single contiguous piece of memory in the rank

   - the mapping->rowStart() value is the global index of the first element ("row") in the rank, and
     rowEnd() is the limit value (end+1)

   What I believe to be true but possibly isn't:

   - the cell space is square (not geometrically but computationally)
   - rows are laid out along the poloidal dimension (probably counterclockwise
     from z=0 along R away from the center, but I don't know that either)

   What is a cell?

   TODO LIST / PRIORITIES

   - Do it for multiple MPI ranks (this has issues)
   - Test it from hermes (test the math)
   - Reuse M when possible, don't recompute if inputs (?) have not changed
   - In general optimize
 */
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
  dirty = true;

  // The mapping covers all the cells - interior, x-boundary, virtual up/down (aka fwd/backwd?)
  const PetscCellMappingPtr& mapping{ops.cellMapping()};
  PetscScalar* x{nullptr};

  // Cell vector masks m_interior, m_virtual, m_x_boundary [notes §3.7.2, §4.4]

  // m_interior does not include the x boundary regions.

  m_interior = PetscCellVector(mapping);
  BOUT_DO_PETSC(VecGetArray(m_interior.raw(), &x));
  mapping->mapOwnedInteriorCells([&](PetscInt global_row, Ind3D, int) {
      x[global_row - mapping->rowStart()] = 1.0;
  });
  BOUT_DO_PETSC(VecRestoreArray(m_interior.raw(), &x));

  // m_interior_diagonal is invariant and reused, so cache it.

  m_interior_diagonal = PetscCellOperator::diagonal(mapping, m_interior);

  PetscCellVector m_virtual{mapping};
  BOUT_DO_PETSC(VecGetArray(m_virtual.raw(), &x));
  mapping->mapLocalYup([&](PetscInt local_row, Ind3D) {
      x[local_row] = 1.0;
  });
  mapping->mapLocalYdown([&](PetscInt local_row, Ind3D) {
      x[local_row] = 1.0;
  });
  BOUT_DO_PETSC(VecRestoreArray(m_virtual.raw(), &x));

  PetscCellVector ones{mapping};
  BOUT_DO_PETSC(VecSet(ones.raw(), 1.0));

  // x boundary is everything that isn't something else [notes §3.7.2, §4.4]

  const PetscCellVector m_x_boundary{ones - m_interior - m_virtual};

  // Compute ?, see notes §3.7.1
  //
  // Note, the prose in the sketch document is incomprehensible here, and the project document is
  // not any better, it has more words but they are not more meaningful.
  //
  // Some facts:
  // - diag(mask)*A selects rows of A according to the mask
  // - S is everywhere 0 or 1
  // - I - S is then 1 or 0 on the diagonal and 0 or -1 elsewhere if S is 1 anywhere but on the
  //   diagonal (it is) - eg (3200, 0) is -1 while (3200, 3200) is 1
  // - diag(m_virt) * (I - S) is the subset of that on virtual cells (NO CHANGE!)
  // - diag(m_virt) * (I - S) + diag(m_x_boundary) further changes some 0 to 1
  //
  // We are creating the "boundary_rows" value which is what?
  // What are we creating here??
  //
  // Virtual cells: x_virt - x_interior = 0 (Neumann) [notes §3.7.1]
  // x-boundary cells: identity, RHS 0.
  // TODO: revisit; test Neumann x-boundary rows (x_b - x_int = 0) as well

  const PetscCellOperator I{PetscCellOperator::diagonal(mapping, ones)};

  // The Neumann operator copies the cells from the interior/x layer into the virtual layers.
  // Note we don't need this to be parallel, so if it blows up we could make it serial by somehow
  // bringing the entire mapping home and doing it locally and then distributing the result.
  // We should expect thousands of ranks in a realistic simulation.
  //printf("%d: makeNeumannOperator\n", getpid());
  const PetscCellOperator S{makeNeumannOperator(mapping, BoundaryDirection::Both)};
  // S is 4800x2 where each row appears to be (index, 1) which scarcely makes sense to me
  // Ah, matrices are or can be sparse so for row y: (x, value) this is (y, x) => value
  // So an identity will have row z: (z, 1) entries
  // Vectors are not sparse I think.
  //
  //  auto zapp = PetscCellOperator::diagonal(mapping, m_virtual) * (I-S) + PetscCellOperator::diagonal(mapping, m_x_boundary);
  //  PetscViewer viewer;
  //  PetscViewerASCIIOpen(PETSC_COMM_WORLD,"mat.output",&viewer);
  //  MatView(zapp.raw(),viewer);
  //VecView(m_x_boundary.raw(), viewer);

  // WTF?  cells or rows?  why "boundary_rows"?  isn't this just the "b"?  "boundary"?
  // diag(m_virtual)·(I − S) + diag(m_xb), invariant [notes]

  // whose boundary?  why rows?
  // this is a matrix, which is why it is called what it is called...
  // the diag makes sense b/c the matrix is square
  boundary_rows = PetscCellOperator::diagonal(mapping, m_virtual) * (I - S)
                  + PetscCellOperator::diagonal(mapping, m_x_boundary);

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

// TODO: If f is frequently unchanged in the calls to setCoefA / setCoefB (unknown; empirical), then
// only dirty if f has changed.  See notes further down about this, in solve(): we may have to
// facilitate this higher up, and indeed the higher layer may have to avoid calling setCoefX.

void InvertParDivFci::setCoefA(const Field3D& f) {
  ASSERT1(localmesh == f.getMesh());
  ASSERT1(location == f.getLocation());
  A = withParallelSlices(f);
  dirty = true;
}

void InvertParDivFci::setCoefB(const Field3D& f) {
  ASSERT1(localmesh == f.getMesh());
  ASSERT1(location == f.getLocation());
  B = withParallelSlices(f);
  dirty = true;
}

// Coefficients need values on virtual cells for Interp±: Neumann copy [notes §4.2]
Field3D InvertParDivFci::withParallelSlices(const Field3D& f) const {
  Field3D result = copy(f); // own data, so we don't modify the caller's field
  // Could communicate before the copy so that they overlap, if the communication is (or can be
  // made) async.
  localmesh->communicate(result);
  result.applyParallelBoundary("parallel_neumann_o1");
  return result;
}

// m_interior = diag(A) + ½[Div− diag(Interp+ B) Grad+ + Div+ diag(Interp− B) Grad−]
// [notes §3.5 step 8, §4.3]
PetscCellOperator InvertParDivFci::assembleInterior() const {
  const auto& p = parallel;

  // TODO: can we reuse any storage here?  We'd be inlining the PetscOperator's primitive operators;
  // these basically amount to misc Petsc calls.  For example, the final *0.5 is just a MatScale,
  // and we pay for a MatDuplicate to create the new matrix.
  //
  // The question is, we can get rid of a bunch of stuff but will avoiding the copies matter or is
  // everything dominated by computation?

  // B on the forward / backward field-line segments, as diagonal matrices
  // [notes §3.5 step 5]
  const PetscForwardLegOperator B_plus = ops.diagonal(p.Interp_plus(B));
  const PetscBackwardLegOperator B_minus = ops.diagonal(p.Interp_minus(B));

  // Div_par(B Grad_par), averaged over the two sides (as in Div_par_K_Grad_par)
  // [notes §3.5 steps 6-7]

  // TODO: Is this initialization of L a copy or do we avoid that?
  // TODO: Why not Div_par_K_Grad_par here?

  PetscCellOperator L =
      (p.Div_minus * B_plus * p.Grad_plus + p.Div_plus * B_minus * p.Grad_minus) * 0.5;

  return ops.diagonal(A) + L;
}

PetscCellOperator InvertParDivFci::assemble() const {
    return m_interior_diagonal * assembleInterior() + boundary_rows;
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

  // b = diag(m_interior) v: 0 on x-boundary and virtual rows [notes §4.6]
  const auto& mapping = ops.cellMapping();
  const auto b = PetscCellVector::pointwiseMultiply(
      m_interior, makePetscCellVector(mapping, withParallelSlices(v)));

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
