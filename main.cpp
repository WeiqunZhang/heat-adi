#include "heat.H"
#include <AMReX.H>

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        Heat heat;
        heat.initData();
        heat.evolve();
    }
    amrex::Finalize();
}
