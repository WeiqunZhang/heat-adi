#ifndef HEAT_H_
#define HEAT_H_

#include <AMReX_Array.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

class Heat
{
public:

    Heat ();

    void initData ();
    void evolve ();

    void writePlotFile (int step) const;

    // The following functions need to be public for CUDA

    amrex::MultiFab buildRhsX (amrex::MultiFab const& phi, amrex::Real dt) const;
    amrex::MultiFab buildRhsY (amrex::MultiFab const& phi_x,
                               amrex::MultiFab const& phi, amrex::Real dt) const;
    amrex::MultiFab buildRhsZ (amrex::MultiFab const& phi_y,
                               amrex::MultiFab const& phi, amrex::Real dt) const;

    void solveImplicitX (amrex::MultiFab& phi, amrex::MultiFab const& rhs,
                         amrex::Real dt) const;
    void solveImplicitY (amrex::MultiFab& phi, amrex::MultiFab const& rhs,
                         amrex::Real dt) const;
    void solveImplicitZ (amrex::MultiFab& phi, amrex::MultiFab const& rhs,
                         amrex::Real dt) const;

private:

    amrex::IntVect m_n_cells;
    int m_max_grid_size = 64;
    amrex::Geometry m_geom;

    int m_max_step = 100;
    amrex::Real m_cfl = 3.;

    int m_plot_int = 0;

    amrex::MultiFab m_phi;
};

#endif
