#include "NavierStokes.hpp"
#include "Preconditioners.hpp"

void
NavierStokes::setup()
{
  std::cout << "===============================================" << std::endl;

  // Create the mesh.
  {
    std::cout << "Initializing the mesh" << std::endl;

    // Read the mesh from file.
    GridIn<dim> grid_in;
    grid_in.attach_triangulation(mesh);

    std::ifstream mesh_file(mesh_file_name);
    grid_in.read_msh(mesh_file);

    std::cout << "  Number of elements = " << mesh.n_active_cells()
              << std::endl;

    std::map<types::boundary_id, unsigned int> boundary_count;
    std::map<types::material_id, unsigned int> material_count;

    for (const auto &cell : mesh.active_cell_iterators())
      {
        ++material_count[cell->material_id()];
        for (const auto &face : cell->face_iterators())
          {
            if (face->at_boundary())
              {
                ++boundary_count[face->boundary_id()];
              }
          }
      }
    std::cout << "  Boundary IDs (id: #faces)" << std::endl;
    for (const auto &[id, n] : boundary_count)
      std::cout << "    " << id << ": " << n << std::endl;

    std::cout << "  Material IDs (id: #cells)" << std::endl;
    for (const auto &[id, n] : material_count)
      std::cout << "    " << id << ": " << n << std::endl;
  }

  std::cout << "-----------------------------------------------" << std::endl;

  // Initialize the finite element space.
  {
    std::cout << "Initializing the finite element space" << std::endl;

    fe_pres = std::make_unique<FE_SimplexP<dim>>(r);
    fe_vel = std::make_unique<FE_SimplexP<dim>>(r+1);
    fe = std::make_unique<FESystem<dim>>(
      *fe_vel, dim,
      *fe_pres, 1
    );

    std::cout << "  Degree of velocity                  = " << fe_vel->degree << std::endl;
    std::cout << "  velocity DoFs per cell              = " << fe_vel->dofs_per_cell
              << std::endl;

    std::cout << "  Degree of pressure                  = " << fe_pres->degree << std::endl;
    std::cout << "  pressure DoFs per cell              = " << fe_pres->dofs_per_cell
              << std::endl;
    
    std::cout << "  Degree                              = " << fe->degree << std::endl;
    std::cout << "  DoFs per cell                       = " << fe->dofs_per_cell
              << std::endl;

    quadrature = std::make_unique<QGaussSimplex<dim>>(fe->degree + 1);

    std::cout << "  Quadrature points per cell          = " << quadrature->size()
              << std::endl;

    quadrature_boundary = std::make_unique<QGaussSimplex<dim - 1>>(fe->degree + 1);

    std::cout << "  Quadrature points per boundary cell = " << quadrature_boundary->size()
              << std::endl;
  }

  std::cout << "-----------------------------------------------" << std::endl;

  // Initialize the DoF handler.
  {
    std::cout << "Initializing the DoF handler" << std::endl;

    dof_handler.reinit(mesh);
    dof_handler.distribute_dofs(*fe);

    std::vector<unsigned int> block_component(dim + 1, 0);
    block_component[dim] = 1;
    DoFRenumbering::component_wise(dof_handler, block_component);

    dofs_per_block =
      DoFTools::count_dofs_per_fe_block(dof_handler, block_component);
    const unsigned int n_u = dofs_per_block[0];
    const unsigned int n_p = dofs_per_block[1];

    std::cout << "  Number of DoFs = " << dof_handler.n_dofs() << std::endl;
  }

  std::cout << "-----------------------------------------------" << std::endl;

  // Initialize the linear system.
  {
    std::cout << "Initializing the linear system" << std::endl;

    std::cout << "  Initializing the sparsity pattern" << std::endl;

    Table<2, DoFTools::Coupling> coupling(dim + 1, dim + 1);
    for (unsigned int c = 0; c < dim + 1; ++c) {
      for (unsigned int d = 0; d < dim + 1; ++d) {
        coupling[c][d] = (c == dim && d == dim) ? DoFTools::none
                                                : DoFTools::always;
      }
    }
    BlockDynamicSparsityPattern dsp(dofs_per_block, dofs_per_block);
    DoFTools::make_sparsity_pattern(dof_handler, coupling, dsp);
    sparsity_pattern.copy_from(dsp);

    std::cout << "  Initializing the system matrix" << std::endl;
    stiffness_matrix.reinit(sparsity_pattern);
    mass_matrix.reinit(sparsity_pattern);
    transport_matrix.reinit(sparsity_pattern);
    system_matrix.reinit(sparsity_pattern);

    std::cout << "  Initializing the system right-hand side" << std::endl;
    system_rhs.reinit(dofs_per_block);
    std::cout << "  Initializing the solution vector" << std::endl;
    solution.reinit(dofs_per_block);
    solution_old.reinit(dofs_per_block);
    std::cout << "  Initializing the forcing term vector" << std::endl;
    forcing_term.reinit(dofs_per_block);

  }
}


void
NavierStokes::assemble()
{
  std::cout << "===============================================" << std::endl;

  std::cout << "  Assembling the stiffness, mass and forcing" << std::endl;

  // Number of local DoFs for each element.
  const unsigned int dofs_per_cell = fe->dofs_per_cell;

  // Number of quadrature points for each element.
  const unsigned int n_q = quadrature->size();

  FEValues<dim> fe_values(*fe,
                          *quadrature,
                          update_values | update_gradients |
                            update_quadrature_points | update_JxW_values);

  const FEValuesExtractors::Vector velocity(0);
  const FEValuesExtractors::Scalar pressure(dim);

  // Local matrix and vector.
  FullMatrix<double> cell_stiffness(dofs_per_cell, dofs_per_cell);
  FullMatrix<double> cell_mass(dofs_per_cell, dofs_per_cell);
  Vector<double>     cell_forcing(dofs_per_cell);

  std::vector<types::global_dof_index> dof_indices(dofs_per_cell);

  // Reset the global matrix and vector, just in case.
  stiffness_matrix = 0.0;
  mass_matrix      = 0.0;
  forcing_term     = 0.0;

  // Assemble the time independent component of the system matrix
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fe_values.reinit(cell);

      cell_stiffness = 0.0;
      cell_mass      = 0.0;
      cell_forcing   = 0.0;

      for (unsigned int q = 0; q < n_q; ++q)
        {
          const double         nu_loc    = nu(fe_values.quadrature_point(q));
          const Tensor<1, dim> f_loc     = f(fe_values.quadrature_point(q));

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
              const Tensor<2, dim> grad_v = fe_values[velocity].gradient(i, q);
              const double         div_v  = fe_values[velocity].divergence(i,q);
              const Tensor<1, dim> v      = fe_values[velocity].value(i, q);
              const double         q_i    = fe_values[pressure].value(i, q);

              for (unsigned int j = 0; j < dofs_per_cell; ++j)
                {
                  const Tensor<2, dim> grad_u = fe_values[velocity].gradient(j, q);
                  const double         div_u  = fe_values[velocity].divergence(j, q);
                  const Tensor<1, dim> u      = fe_values[velocity].value(j, q);
                  const double         p_j    = fe_values[pressure].value(j, q);

                  cell_stiffness(i, j) += (nu_loc * scalar_product(grad_u, grad_v)
                                       - p_j * div_v
                                       - q_i * div_u)
                                       * fe_values.JxW(q);

                  cell_mass(i, j)      += scalar_product(u, v) * fe_values.JxW(q);
                }

              cell_forcing(i) += scalar_product(f_loc, v) * fe_values.JxW(q);
            }
        }

      cell->get_dof_indices(dof_indices);

      stiffness_matrix.add(dof_indices, cell_stiffness);
      mass_matrix.add(dof_indices, cell_mass);
      forcing_term.add(dof_indices, cell_forcing);
    }
}

void NavierStokes::select_preconditioner_and_solve(SolverGMRES<BlockVector<double>> &solver)
{
  switch (preconditioner_type)
  {
    case Preconditioners::Type::Identity:
    {
      PreconditionIdentity preconditioner;

      solver.solve(system_matrix, solution,
                   system_rhs, preconditioner);

      break;
    }

    case Preconditioners::Type::aSIMPLE:
    {
      Preconditioners::ApproxSimplePreconditioner preconditioner;

      preconditioner.initialize(
          system_matrix.block(0,0),
          system_matrix.block(0,1),
          system_matrix.block(1,0));

      solver.solve(system_matrix, solution,
                   system_rhs, preconditioner);

      break;
    }

    case Preconditioners::Type::SIMPLE:
    {
      Preconditioners::SimplePreconditioner preconditioner;

      preconditioner.initialize(
          system_matrix.block(0,0),
          system_matrix.block(0,1),
          system_matrix.block(1,0));

      solver.solve(system_matrix, solution,
                   system_rhs, preconditioner);

      break;
    }

    case Preconditioners::Type::Yosida:
    {
      Preconditioners::YosidaPreconditioner preconditioner;
    
      preconditioner.initialize(
          system_matrix.block(0,0),
          system_matrix.block(0,1),
          system_matrix.block(1,0),
          mass_matrix.block(0,0),
          dt);
      
      solver.solve(system_matrix, solution,
                   system_rhs, preconditioner);
      
      break;
    }

    case Preconditioners::Type::aYosida:
    {
      Preconditioners::ApproxYosidaPreconditioner preconditioner;
    
      preconditioner.initialize(
          system_matrix.block(0,0),
          system_matrix.block(0,1),
          system_matrix.block(1,0),
          mass_matrix.block(0,0),
          dt);
    
      solver.solve(system_matrix, solution,
                   system_rhs, preconditioner);
    
      break;
    }

    default:
      AssertThrow(false, ExcMessage("Unknown preconditioner."));
  }
}

void
NavierStokes::solve_time_step(const unsigned int time_step)
{
  // Assemble transport matrix.
  const unsigned int dofs_per_cell = fe->dofs_per_cell;

  // Number of quadrature points for each element.
  const unsigned int n_q = quadrature->size();

  FEValues<dim> fe_values(*fe,
                          *quadrature,
                          update_values | update_gradients |
                            update_quadrature_points | update_JxW_values);

  const FEValuesExtractors::Vector velocity(0);

  FullMatrix<double> cell_transport(dofs_per_cell, dofs_per_cell);

  std::vector<types::global_dof_index> dof_indices(dofs_per_cell);

  // Old velocity at the quadrature points of the current cell.
  std::vector<Tensor<1, dim>> w_values(n_q);
  std::vector<double> w_div_values(n_q);

  transport_matrix = 0.0;
  cell_transport   = 0.0;

  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fe_values.reinit(cell);
      cell_transport = 0.0;

      fe_values[velocity].get_function_values(solution_old, w_values);
      fe_values[velocity].get_function_divergences(solution_old, w_div_values);

      for (unsigned int q = 0; q < n_q; ++q)
        {
          const Tensor<1, dim> &w = w_values[q];
          const double w_div      = w_div_values[q];

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
              const Tensor<1, dim> v = fe_values[velocity].value(i, q);

              for (unsigned int j = 0; j < dofs_per_cell; ++j)
                {
                  const Tensor<1, dim> u      = fe_values[velocity].value(j, q);
                  const Tensor<2, dim> grad_u = fe_values[velocity].gradient(j, q);

                  cell_transport(i, j) += scalar_product(grad_u * w, v) * fe_values.JxW(q);
                  //cell_transport(i, j) += 0.5 * w_div * scalar_product(v, u) * fe_values.JxW(q);
                }
            }
        }

      cell->get_dof_indices(dof_indices);

      transport_matrix.add(dof_indices, cell_transport);
    }

  // Build LHS (M/dt + theta * (A + C)).
  system_matrix.copy_from(mass_matrix);
  system_matrix *= 1.0 / dt;
  system_matrix.add(theta, stiffness_matrix);
  system_matrix.add(theta, transport_matrix);

  // Build RHS ((M/dt - (1-theta) (A + C)) u_old + F).
  BlockVector<double> tmp(dofs_per_block);
  system_rhs = forcing_term;
  mass_matrix.vmult(tmp, solution_old);
  system_rhs.add(1.0 / dt, tmp);
  stiffness_matrix.vmult(tmp, solution_old);
  system_rhs.add(-(1.0 - theta), tmp);
  transport_matrix.vmult(tmp, solution_old);
  system_rhs.add(-(1.0 - theta), tmp);

  // Boundary conditions.
  {
    InletVelocity inlet(time_step * dt);
    Functions::ZeroFunction<dim> zero(dim+1);

    std::map<types::boundary_id, const Function<dim> *> boundary_functions;
    boundary_functions[1] = &inlet;
    boundary_functions[3] = &zero;
    boundary_functions[4] = &zero;
    boundary_functions[5] = &zero;

    std::map<types::global_dof_index, double> boundary_values;
    VectorTools::interpolate_boundary_values(dof_handler,
                                             boundary_functions,
                                             boundary_values,
                                             fe->component_mask(velocity));

    MatrixTools::apply_boundary_values(
      boundary_values, system_matrix, solution, system_rhs, false);
  }

  // Initialize GMRES.
  ReductionControl solver_control(20000, 1.0e-10, 1.0e-6);
  SolverGMRES<BlockVector<double>>::AdditionalData gmres_data(200);
  gmres_data.right_preconditioning = true;
  SolverGMRES<BlockVector<double>> solver(solver_control, gmres_data);
  std::cout << "  Solving the linear system Ayosida" << std::endl;

  // Initialize the selected preconditioner and solve.
  select_preconditioner_and_solve(solver);

  // Print solver statistics.
  std::cout << "  t = " << time << ", " << solver_control.last_step() << " GMRES iterations"
            << std::endl;
}

// Function for computing forces on the cylinder boundary
Tensor<1, NavierStokes::dim> NavierStokes::compute_forces(const types::boundary_id cylinder_id) const
{
  // Initialize total force to zero.
  Tensor<1, dim> forces;

  // Number of quadrature points per face.
  const unsigned int n_q = quadrature_boundary->size();

  // Evaluate finite element quantities on boundary faces.
  FEFaceValues<dim> fe_face_values(
    *fe,
    *quadrature_boundary,
    update_values |
    update_gradients |
    update_quadrature_points |
    update_normal_vectors |
    update_JxW_values);

  // Extract velocity and pressure components.
  const FEValuesExtractors::Vector velocity(0);
  const FEValuesExtractors::Scalar pressure(dim);

  // Storage for velocity gradients and pressure.
  std::vector<Tensor<2, dim>> grad_u(n_q);
  std::vector<double> p(n_q);

  unsigned int cylinder_faces = 0;

  // Loop over all active cells.
  for (const auto &cell : dof_handler.active_cell_iterators())
  {
    // Loop over all faces of the current cell.
    for (unsigned int face = 0; face < cell->n_faces(); ++face)
    {
      // Only consider faces belonging to the cylinder.
      if (cell->face(face)->at_boundary() &&
          cell->face(face)->boundary_id() == cylinder_id)
      {
        ++cylinder_faces;

        fe_face_values.reinit(cell, face);

        // Evaluate velocity gradients and pressure.
        fe_face_values[velocity].get_function_gradients(
          solution, grad_u);

        fe_face_values[pressure].get_function_values(
          solution, p);

        // Integrate over the current face.
        for (unsigned int q = 0; q < n_q; ++q)
        {
          // Outward normal of the fluid domain.
          const Tensor<1, dim> normal =
            fe_face_values.normal_vector(q);

          // Local viscosity.
          const double nu_loc =
            nu(fe_face_values.quadrature_point(q));

          // Pressure contribution.
          const Tensor<1, dim> pressure_force =
            p[q] * normal;

          // Viscous contribution.
          const Tensor<1, dim> viscous_force =
            -nu_loc * (grad_u[q] + transpose(grad_u[q])) * normal;

          // Add contribution to the total force.
          forces += (pressure_force + viscous_force)
                    * fe_face_values.JxW(q);
        }
      }
    }
  }

  AssertThrow(cylinder_faces > 0,
              ExcMessage("Cylinder boundary ID not found."));

  return forces;
}

void
NavierStokes::output_forces(const unsigned int time_step) const
{
  
  // Calculate the reference Reynolds number.
  const double Re_ref = reference_reynolds();

  // Calculate drag and lift forces.
  const Tensor<1, dim> forces = compute_forces(cylinder_id);

  const double FD = forces[0];
  const double FL = forces[1];

  // Calculate drag and lift coefficients.
  const double CD = FD / (U_ref * U_ref * D);
  const double CL = FL / (U_ref * U_ref * D);

  // Create a new CSV file on the first time step.
  // Append results on subsequent time steps.
  std::ofstream force_file(
    "forces.csv",
    time_step == 1 ? std::ios::trunc : std::ios::app);

  AssertThrow(force_file.is_open(),
              ExcMessage("Could not open forces.csv"));

  force_file << std::setprecision(12);

  // Write column names only once.
  if (time_step == 1)
    force_file << "time,Re_ref,FD,FL,CD_project,CL_project\n";

  // Write results.
  force_file << time << ","
             << Re_ref << ","
             << FD << ","
             << FL << ","
             << CD << ","
             << CL << "\n";

  // Print results to terminal.
  std::cout << "  CD = " << CD
            << ", CL = " << CL << std::endl;
}

void
NavierStokes::solve()
{
  std::cout << "===============================================" << std::endl;

  // PreconditionIdentity preconditioner;

  // PreconditionJacobi preconditioner;
  // preconditioner.initialize(system_matrix);

  // PreconditionSOR preconditioner;
  // preconditioner.initialize(
  //   system_matrix,
  //   PreconditionSOR<SparseMatrix<double>>::AdditionalData(1.0));

  //PreconditionSSOR preconditioner;
  //preconditioner.initialize(
  //  system_matrix, PreconditionSSOR<SparseMatrix<double>>::AdditionalData(1.0));
  
  // Set up the initial condition.
  VectorTools::interpolate(dof_handler, u0, solution);

  time                            = 0.0;
  unsigned int time_step          = 0;
  const unsigned int output_every = 10;

  output(time_step);
  while (time < T - 0.5 * dt)
  {
    time = time_step * dt;
    ++time_step;

    solution_old = solution;
    solve_time_step(time_step);

    output_forces(time_step);

    if (time_step % output_every == 0)
      output(time_step);
  }
}


void
NavierStokes::output(const unsigned int &time_step) const
{
  std::cout << "===============================================" << std::endl;

  std::vector<std::string> names(dim, "velocity");
  names.push_back("pressure");

  std::vector<DataComponentInterpretation::DataComponentInterpretation>
    interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
  interpretation.push_back(DataComponentInterpretation::component_is_scalar);

  DataOut<dim> data_out;

  data_out.add_data_vector(dof_handler, solution, names, interpretation);
  data_out.build_patches();

  // Use std::filesystem to construct the output file name based on the
  // mesh file name.
  const std::filesystem::path mesh_path(mesh_file_name);
  std::ostringstream name;
  name << "output-" << mesh_path.stem().string() << "-"
       << std::setfill('0') << std::setw(5) << time_step << ".vtu";
  
  std::ofstream output_file(name.str());
  data_out.write_vtu(output_file);

  times_and_names.emplace_back(time, name.str());
  std::ofstream pvd_output("output-" + mesh_path.stem().string() + ".pvd");
  DataOutBase::write_pvd_record(pvd_output, times_and_names);

  std::cout << "Output written to " << name.str() << std::endl;
}

/*
double
DiffusionReaction::compute_error(const VectorTools::NormType &norm_type,
                                 const Function<dim> &exact_solution) const
{
  const QGaussSimplex<dim> quadrature_error(r + 2);

  FE_SimplexP<dim> fe_linear(1);
  MappingFE        mapping(fe_linear);

  Vector<double> error_per_cell(mesh.n_active_cells());
  VectorTools::integrate_difference(mapping,
                                    dof_handler,
                                    solution,
                                    exact_solution,
                                    error_per_cell,
                                    quadrature_error,
                                    norm_type);

  const double error =
    VectorTools::compute_global_error(mesh, error_per_cell, norm_type);

  return error;
}
  */