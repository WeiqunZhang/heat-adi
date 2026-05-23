
#include "heat.H"

#include <AMReX_FArrayBox.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>

#include <algorithm>
#include <cmath>

using namespace amrex;

Heat::Heat ()
{
    static_assert(AMREX_SPACEDIM == 3, "3D only");

    ParmParse pp("heat");
    pp.getarr("n_cells", m_n_cells);
    pp.query("max_grid_size", m_max_grid_size);

    RealVect prob_lo, prob_hi;
    pp.getarr("prob_lo", prob_lo);
    pp.getarr("prob_hi", prob_hi);

    pp.query("max_step", m_max_step);
    pp.query("cfl", m_cfl);

    pp.query("plot_int", m_plot_int);

    Box domain(IntVect(0), m_n_cells-1);
    RealBox real_box(prob_lo.begin(), prob_hi.begin());
    Array<int,AMREX_SPACEDIM> is_periodic{AMREX_D_DECL(0,0,0)};

    m_geom.define(domain, real_box, CoordSys::cartesian, is_periodic);

    BoxArray grids(domain);
    grids.maxSize(m_max_grid_size);

    DistributionMapping dmap(grids);

    m_phi.define(grids, dmap, 1, 0);
}

void Heat::initData ()
{
    const auto dx = m_geom.CellSizeArray();
    const auto prob_lo = m_geom.ProbLoArray();
    const auto prob_hi = m_geom.ProbHiArray();

    const Real x0 = Real(0.5) * (prob_lo[0] + prob_hi[0]);
    const Real y0 = Real(0.5) * (prob_lo[1] + prob_hi[1]);
    const Real z0 = Real(0.5) * (prob_lo[2] + prob_hi[2]);
    const Real sigma = Real(0.1) * std::min({prob_hi[0] - prob_lo[0],
                                             prob_hi[1] - prob_lo[1],
                                             prob_hi[2] - prob_lo[2]});
    const Real inv_two_sigma2 = Real(0.5) / (sigma * sigma);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion());
#endif
    for (MFIter mfi(m_phi, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<Real>& phi = m_phi.array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
            const Real y = prob_lo[1] + (j + Real(0.5)) * dx[1];
            const Real z = prob_lo[2] + (k + Real(0.5)) * dx[2];
            const Real r2 = (x - x0) * (x - x0) +
                            (y - y0) * (y - y0) +
                            (z - z0) * (z - z0);

            phi(i,j,k) = std::exp(-r2 * inv_two_sigma2);
        });
    }
}

void Heat::evolve ()
{
    const auto dx = m_geom.CellSizeArray();

    const Real dt = m_cfl * Real(0.5) / (Real(1.0)/(dx[0]*dx[0]) +
                                         Real(1.0)/(dx[1]*dx[1]) +
                                         Real(1.0)/(dx[2]*dx[2]));

    Box const& domain = m_geom.Domain();
    const int nprocs = ParallelDescriptor::NProcs();
    // ba?'s boxes span the entire domain in the ?-direction.
    BoxArray bax = amrex::decompose(domain, nprocs, {false,true ,true });
    BoxArray bay = amrex::decompose(domain, nprocs, {true ,false,true });
    BoxArray baz = amrex::decompose(domain, nprocs, {true ,true ,false});

    MultiFab phi_x(bax, DistributionMapping(bax), 1, IntVect(1,1,1));
    MultiFab phi_y(bay, DistributionMapping(bay), 1, IntVect(0,1,0));
    MultiFab phi_z(baz, DistributionMapping(baz), 1, IntVect(0,0,1));

    if (m_plot_int > 0) {
        writePlotFile(0);
    }

    for (int istep = 0; istep < m_max_step; ++istep)
    {
        // Douglas-Gunn ADI step for phi_t = (Dxx + Dyy + Dzz) phi.
        // Reference: J. Douglas Jr. and J. E. Gunn, "Alternating Direction
        // Methods for Parabolic Systems in m Space Variables," Journal of the
        // ACM 9(4), 450-456 (1962), https://doi.org/10.1145/321138.321142.

        // Stage 1: Solve for phi_x
        //   (phi_x - phi) / dt = (Dxx phi_x + Dxx phi)/2 + (Dyy+Dzz) phi
        //   i.e., (I - dt/2*Dxx) phi_x = (I + dt/2*Dxx + dt*Dyy + dt*Dzz) phi
        //
        // Copy from original layout to the x-direction pencil layout,
        // including ghost cells.
        phi_x.ParallelCopy(m_phi, 0, 0, 1, IntVect(0), phi_x.nGrowVect(),
                           m_geom.periodicity());
        MultiFab rhs = buildRhsX(phi_x, dt);
        solveImplicitX(phi_x, rhs, dt);

        // Stage 2: Solve for phi_y
        //   (phi_y - phi_x) / dt = (Dyy phi_y - Dyy phi)/2
        //   i.e., (I - dt/2*Dyy) phi_y = phi_x - dt/2*Dyy phi
        //
        // Copy from original layout to the y-direction pencil layout,
        // including ghost cells.
        phi_y.ParallelCopy(m_phi, 0, 0, 1, IntVect(0), phi_y.nGrowVect(),
                           m_geom.periodicity());
        rhs = buildRhsY(phi_x, phi_y, dt);
        solveImplicitY(phi_y, rhs, dt);

        // Stage 3: Solve for phi_z
        //   (phi_z - phi_y) / dt = (Dzz phi_z - Dzz phi)/2
        //   i.e., (I - dt/2*Dzz) phi_z = phi_y - dt/2*Dzz phi
        //
        // Copy from original layout to the z-direction pencil layout,
        // including ghost cells.
        phi_z.ParallelCopy(m_phi, 0, 0, 1, IntVect(0), phi_z.nGrowVect(),
                           m_geom.periodicity());
        rhs = buildRhsZ(phi_y, phi_z, dt);
        solveImplicitZ(phi_z, rhs, dt);

        m_phi.ParallelCopy(phi_z);

        if (m_plot_int > 0 && (istep+1)%m_plot_int == 0) {
            writePlotFile(istep+1);
        }
    }
}

// For simplicitty, Neumann boundary is assumed.
MultiFab Heat::buildRhsX (MultiFab const& phi, Real dt) const
{
    MultiFab rhs(phi.boxArray(), phi.DistributionMap(), 1, 0);

    const auto dx = m_geom.CellSizeArray();
    const Real rx = dt / (dx[0]*dx[0]);
    const Real ry = dt / (dx[1]*dx[1]);
    const Real rz = dt / (dx[2]*dx[2]);
    const auto domain = m_geom.Domain();
    const int ilo = domain.smallEnd(0);
    const int ihi = domain.bigEnd(0);
    const int jlo = domain.smallEnd(1);
    const int jhi = domain.bigEnd(1);
    const int klo = domain.smallEnd(2);
    const int khi = domain.bigEnd(2);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion());
#endif
    for (MFIter mfi(rhs, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<Real>& rhs_arr = rhs.array(mfi);
        const Array4<Real const>& phi_arr = phi.const_array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int im = (i == ilo) ? i : i-1;
            const int ip = (i == ihi) ? i : i+1;
            const int jm = (j == jlo) ? j : j-1;
            const int jp = (j == jhi) ? j : j+1;
            const int km = (k == klo) ? k : k-1;
            const int kp = (k == khi) ? k : k+1;

            const Real dxx = phi_arr(ip,j,k) - Real(2.0)*phi_arr(i,j,k) + phi_arr(im,j,k);
            const Real dyy = phi_arr(i,jp,k) - Real(2.0)*phi_arr(i,j,k) + phi_arr(i,jm,k);
            const Real dzz = phi_arr(i,j,kp) - Real(2.0)*phi_arr(i,j,k) + phi_arr(i,j,km);

            rhs_arr(i,j,k) = phi_arr(i,j,k) + Real(0.5)*rx*dxx + ry*dyy + rz*dzz;
        });
    }

    return rhs;
}

// For simplicitty, Neumann boundary is assumed.
MultiFab Heat::buildRhsY (MultiFab const& phi_x, MultiFab const& phi, Real dt) const
{
    MultiFab rhs(phi.boxArray(), phi.DistributionMap(), 1, 0);
    rhs.ParallelCopy(phi_x);

    const auto dx = m_geom.CellSizeArray();
    const Real ry = dt / (dx[1]*dx[1]);
    const auto domain = m_geom.Domain();
    const int jlo = domain.smallEnd(1);
    const int jhi = domain.bigEnd(1);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion());
#endif
    for (MFIter mfi(rhs, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<Real>& rhs_arr = rhs.array(mfi);
        const Array4<Real const>& phi_arr = phi.const_array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int jm = (j == jlo) ? j : j-1;
            const int jp = (j == jhi) ? j : j+1;
            const Real dyy = phi_arr(i,jp,k) - Real(2.0)*phi_arr(i,j,k) + phi_arr(i,jm,k);

            rhs_arr(i,j,k) += Real(-0.5)*ry*dyy;
        });
    }

    return rhs;
}

// For simplicitty, Neumann boundary is assumed.
MultiFab Heat::buildRhsZ (MultiFab const& phi_y, MultiFab const& phi, Real dt) const
{
    MultiFab rhs(phi.boxArray(), phi.DistributionMap(), 1, 0);
    rhs.ParallelCopy(phi_y);

    const auto dx = m_geom.CellSizeArray();
    const Real rz = dt / (dx[2]*dx[2]);
    const auto domain = m_geom.Domain();
    const int klo = domain.smallEnd(2);
    const int khi = domain.bigEnd(2);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion());
#endif
    for (MFIter mfi(rhs, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<Real>& rhs_arr = rhs.array(mfi);
        const Array4<Real const>& phi_arr = phi.const_array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int km = (k == klo) ? k : k-1;
            const int kp = (k == khi) ? k : k+1;
            const Real dzz = phi_arr(i,j,kp) - Real(2.0)*phi_arr(i,j,k) + phi_arr(i,j,km);

            rhs_arr(i,j,k) += Real(-0.5)*rz*dzz;
        });
    }

    return rhs;
}

// Solve (I - dt/2*Dxx) phi = rhs on independent x-lines.
// For simplicitty, Neumann boundary is assumed.
void Heat::solveImplicitX (MultiFab& phi, MultiFab const& rhs, Real dt) const
{
    const auto dx = m_geom.CellSizeArray();
    const Real alpha = Real(0.5) * dt / (dx[0]*dx[0]);

    for (MFIter mfi(rhs); mfi.isValid(); ++mfi)
    {
        auto const& box = mfi.validbox();
        auto const& b2d = amrex::makeSlab(box, 0, 0);
        auto const& rhs_arr = rhs.const_array(mfi);
        auto const& phi_arr = phi.array(mfi);

        const int ilo = box.smallEnd(0);
        const int ihi = box.bigEnd(0);
        AMREX_ALWAYS_ASSERT(ihi > ilo);

        FArrayBox tridiag_workspace(box,1,The_Async_Arena());
        auto const& scratch = tridiag_workspace.array(0);
        amrex::ParallelForOMP(b2d, [=] AMREX_GPU_DEVICE (int, int j, int k) noexcept
        {
            const Real offdiag = -alpha;

            Real denom = Real(1.0) + alpha;
            scratch(ilo,j,k) = offdiag;
            scratch(ilo,j,k) /= denom;
            phi_arr(ilo,j,k) = rhs_arr(ilo,j,k) / denom;

            for (int i = ilo+1; i <= ihi; ++i) {
                const Real lower = offdiag;
                const Real diag = (i == ihi) ? Real(1.0) + alpha : Real(1.0) + Real(2.0)*alpha;
                const Real upper = (i == ihi) ? Real(0.0) : offdiag;

                denom = diag - lower*scratch(i-1,j,k);
                scratch(i,j,k) = upper / denom;
                phi_arr(i,j,k) = (rhs_arr(i,j,k) - lower*phi_arr(i-1,j,k)) / denom;
            }

            for (int i = ihi-1; i >= ilo; --i) {
                phi_arr(i,j,k) -= scratch(i,j,k)*phi_arr(i+1,j,k);
            }
        });
    }
}

// Solve (I - dt/2*Dyy) phi = rhs on independent y-lines.
// For simplicitty, Neumann boundary is assumed.
void Heat::solveImplicitY (MultiFab& phi, MultiFab const& rhs, Real dt) const
{
    const auto dx = m_geom.CellSizeArray();
    const Real alpha = Real(0.5) * dt / (dx[1]*dx[1]);

    for (MFIter mfi(rhs); mfi.isValid(); ++mfi)
    {
        auto const& box = mfi.validbox();
        auto const& b2d = amrex::makeSlab(box, 1, 0);
        auto const& rhs_arr = rhs.const_array(mfi);
        auto const& phi_arr = phi.array(mfi);

        const int jlo = box.smallEnd(1);
        const int jhi = box.bigEnd(1);
        AMREX_ALWAYS_ASSERT(jhi > jlo);

        FArrayBox tridiag_workspace(box,1,The_Async_Arena());
        auto const& scratch = tridiag_workspace.array(0);
        amrex::ParallelForOMP(b2d, [=] AMREX_GPU_DEVICE (int i, int, int k) noexcept
        {
            const Real offdiag = -alpha;

            Real denom = Real(1.0) + alpha;
            scratch(i,jlo,k) = offdiag;
            scratch(i,jlo,k) /= denom;
            phi_arr(i,jlo,k) = rhs_arr(i,jlo,k) / denom;

            for (int j = jlo+1; j <= jhi; ++j) {
                const Real lower = offdiag;
                const Real diag = (j == jhi) ? Real(1.0) + alpha : Real(1.0) + Real(2.0)*alpha;
                const Real upper = (j == jhi) ? Real(0.0) : offdiag;

                denom = diag - lower*scratch(i,j-1,k);
                scratch(i,j,k) = upper / denom;
                phi_arr(i,j,k) = (rhs_arr(i,j,k) - lower*phi_arr(i,j-1,k)) / denom;
            }

            for (int j = jhi-1; j >= jlo; --j) {
                phi_arr(i,j,k) -= scratch(i,j,k)*phi_arr(i,j+1,k);
            }
        });
    }
}

// Solve (I - dt/2*Dzz) phi = rhs on independent z-lines.
// For simplicitty, Neumann boundary is assumed.
void Heat::solveImplicitZ (MultiFab& phi, MultiFab const& rhs, Real dt) const
{
    const auto dx = m_geom.CellSizeArray();
    const Real alpha = Real(0.5) * dt / (dx[2]*dx[2]);

    for (MFIter mfi(rhs); mfi.isValid(); ++mfi)
    {
        auto const& box = mfi.validbox();
        auto const& b2d = amrex::makeSlab(box, 2, 0);
        auto const& rhs_arr = rhs.const_array(mfi);
        auto const& phi_arr = phi.array(mfi);

        const int klo = box.smallEnd(2);
        const int khi = box.bigEnd(2);
        AMREX_ALWAYS_ASSERT(khi > klo);

        FArrayBox tridiag_workspace(box,1,The_Async_Arena());
        auto const& scratch = tridiag_workspace.array(0);
        amrex::ParallelForOMP(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            const Real offdiag = -alpha;

            Real denom = Real(1.0) + alpha;
            scratch(i,j,klo) = offdiag;
            scratch(i,j,klo) /= denom;
            phi_arr(i,j,klo) = rhs_arr(i,j,klo) / denom;

            for (int k = klo+1; k <= khi; ++k) {
                const Real lower = offdiag;
                const Real diag = (k == khi) ? Real(1.0) + alpha : Real(1.0) + Real(2.0)*alpha;
                const Real upper = (k == khi) ? Real(0.0) : offdiag;

                denom = diag - lower*scratch(i,j,k-1);
                scratch(i,j,k) = upper / denom;
                phi_arr(i,j,k) = (rhs_arr(i,j,k) - lower*phi_arr(i,j,k-1)) / denom;
            }

            for (int k = khi-1; k >= klo; --k) {
                phi_arr(i,j,k) -= scratch(i,j,k)*phi_arr(i,j,k+1);
            }
        });
    }
}

void Heat::writePlotFile (int step) const
{
    WriteMLMF(amrex::Concatenate("plt", step, 5), {&m_phi}, {m_geom});
}

