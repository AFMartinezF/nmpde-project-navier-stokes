
#include "NavierStokes.hpp"

// Default dimension is 2 unless specified during compilation.
#ifndef DIM
#define DIM 2
#endif

int main(int argc, char *argv[])
{
    // Initialize MPI
    dealii::Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

    constexpr unsigned int dim = DIM;

    // Check command-line arguments
    if (argc != 4)
    {
        std::cerr << "Usage: " << argv[0]
                  << " mesh_file dt n_steps" << std::endl;
        return 1;
    }

    const std::string mesh_file_name = argv[1];
    const double dt = std::stod(argv[2]);
    const unsigned int n_steps = std::stoi(argv[3]);

    if (dt <= 0.0 || n_steps == 0)
    {
        std::cerr << "dt and n_steps must be positive." << std::endl;
        return 1;
    }

    // Simulation parameters
    const unsigned int r = 1;
    const double theta = 1.0;
    const double T = n_steps * dt;

    // Initial condition: zero velocity and pressure
    const dealii::Functions::ZeroFunction<dim> u0(dim + 1);

    // Kinematic viscosity
    const std::function<double(const dealii::Point<dim> &)> nu =
        [](const dealii::Point<dim> &)
        {
            return 1.0e-3;
        };

    // Body force: zero in all spatial directions
    const std::function<dealii::Tensor<1, dim>(const dealii::Point<dim> &)> f =
        [](const dealii::Point<dim> &)
        {
            return dealii::Tensor<1, dim>();
        };

    // Initialize Navier-Stokes problem
    NavierStokes<dim> problem(
        mesh_file_name,
        r,
        T,
        dt,
        theta,
        nu,
        f,
        u0,
        Preconditioners::Type::aSIMPLE
    );

    // Run benchmark
    problem.setup();
    problem.assemble();
    problem.solve();

    return 0;
}
