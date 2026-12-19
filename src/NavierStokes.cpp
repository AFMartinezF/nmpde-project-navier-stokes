#include "NavierStokes.hpp"

void
NavierStokes::setup()
{
  dealii::TimerOutput::Scope timer_section(timer, "setup");

  pcout << "===============================================" << std::endl;

  // Create the mesh.
  {
    pcout << "Initializing the mesh" << std::endl;

    // Read the mesh from file.
    dealii::Triangulation<dim> mesh_serial;
    GridIn<dim> grid_in;
    grid_in.attach_triangulation(mesh_serial);

    std::ifstream mesh_file(mesh_file_name);
    grid_in.read_msh(mesh_file);

    pcout << "  Number of elements = " << mesh_serial.n_active_cells()
          << std::endl;

    std::map<types::boundary_id, unsigned int> boundary_count;
    std::map<types::material_id, unsigned int> material_count;

    for (const auto &cell : mesh_serial.active_cell_iterators())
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
    pcout << "  Boundary IDs (id: #faces)" << std::endl;
    for (const auto &[id, n] : boundary_count)
      pcout << "    " << id << ": " << n << std::endl;

    pcout << "  Material IDs (id: #cells)" << std::endl;
    for (const auto &[id, n] : material_count)
      pcout << "    " << id << ": " << n << std::endl;

    const unsigned int mpi_size = dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
    dealii::GridTools::partition_triangulation(mpi_size, mesh_serial);
    const dealii::TriangulationDescription::Description<dim, dim> description =
      dealii::TriangulationDescription::Utilities::create_description_from_triangulation(
        mesh_serial, MPI_COMM_WORLD);
    mesh.create_triangulation(description);
  }

  pcout << "-----------------------------------------------" << std::endl;

  // Initialize the finite element space.
  {
    pcout << "Initializing the finite element space" << std::endl;

    fe_pres = std::make_unique<FE_SimplexP<dim>>(r);
    fe_vel = std::make_unique<FE_SimplexP<dim>>(r+1);
    fe = std::make_unique<FESystem<dim>>(
      *fe_vel, dim,
      *fe_pres, 1
    );

    pcout << "  Degree of velocity                  = " << fe_vel->degree << std::endl;
    pcout << "  velocity DoFs per cell              = " << fe_vel->dofs_per_cell
          << std::endl;

    pcout << "  Degree of pressure                  = " << fe_pres->degree << std::endl;
    pcout << "  pressure DoFs per cell              = " << fe_pres->dofs_per_cell
          << std::endl;
    
    pcout << "  Degree                              = " << fe->degree << std::endl;
    pcout << "  DoFs per cell                       = " << fe->dofs_per_cell
          << std::endl;

    quadrature = std::make_unique<QGaussSimplex<dim>>(fe->degree + 1);

    pcout << "  Quadrature points per cell          = " << quadrature->size()
          << std::endl;

    quadrature_boundary = std::make_unique<QGaussSimplex<dim - 1>>(fe->degree + 1);

    pcout << "  Quadrature points per boundary cell = " << quadrature_boundary->size()
          << std::endl;
  }

  pcout << "-----------------------------------------------" << std::endl;

  // Initialize the DoF handler.
  {
    pcout << "Initializing the DoF handler" << std::endl;

    dof_handler.reinit(mesh);
    dof_handler.distribute_dofs(*fe);

    std::vector<unsigned int> block_component(dim + 1, 0);
    block_component[dim] = 1;
    DoFRenumbering::component_wise(dof_handler, block_component);

    dofs_per_block =
      DoFTools::count_dofs_per_fe_block(dof_handler, block_component);
    const dealii::types::global_dof_index n_u = dofs_per_block[0];
    const dealii::types::global_dof_index n_p = dofs_per_block[1];

    const dealii::IndexSet owned_dofs = dof_handler.locally_owned_dofs();
    const dealii::IndexSet relevant_dofs =
      dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);
    block_owned_dofs    = {owned_dofs.get_view(0, n_u), owned_dofs.get_view(n_u, n_u + n_p)};
    block_relevant_dofs = {relevant_dofs.get_view(0, n_u), relevant_dofs.get_view(n_u, n_u + n_p)};

    pcout << "  Number of DoFs = " << dof_handler.n_dofs() << std::endl;
  }

  pcout << "-----------------------------------------------" << std::endl;

  // Initialize the linear system.
  {
    pcout << "Initializing the linear system" << std::endl;

    pcout << "  Initializing the sparsity pattern" << std::endl;

    Table<2, DoFTools::Coupling> coupling(dim + 1, dim + 1);
    for (unsigned int c = 0; c < dim + 1; ++c) {
      for (unsigned int d = 0; d < dim + 1; ++d) {
        coupling[c][d] = (c == dim && d == dim) ? DoFTools::none
                                                : DoFTools::always;
      }
    }
    sparsity_pattern.reinit(block_owned_dofs, MPI_COMM_WORLD);
    DoFTools::make_sparsity_pattern(dof_handler, coupling, sparsity_pattern);
    sparsity_pattern.compress();

    pcout << "  Initializing the system matrix" << std::endl;
    stiffness_matrix.reinit(sparsity_pattern);
    mass_matrix.reinit(sparsity_pattern);
    transport_matrix.reinit(sparsity_pattern);
    system_matrix.reinit(sparsity_pattern);

    pcout << "  Initializing the system right-hand side" << std::endl;
    system_rhs.reinit(block_owned_dofs, MPI_COMM_WORLD);
    pcout << "  Initializing the solution vector" << std::endl;
    solution.reinit(block_owned_dofs, MPI_COMM_WORLD);
    solution_old.reinit(block_owned_dofs, block_relevant_dofs, MPI_COMM_WORLD);
    pcout << "  Initializing the forcing term vector" << std::endl;
    forcing_term.reinit(block_owned_dofs, MPI_COMM_WORLD);

  }
}


void
NavierStokes::assemble()
{
  dealii::TimerOutput::Scope timer_section(timer, "assemble constant matrices");

  pcout << "===============================================" << std::endl;

  pcout << "  Assembling the stiffness, mass and forcing" << std::endl;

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
      if (!cell->is_locally_owned()) continue;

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

  stiffness_matrix.compress(dealii::VectorOperation::add);
  mass_matrix.compress(dealii::VectorOperation::add);
  forcing_term.compress(dealii::VectorOperation::add);
}

void
NavierStokes::solve_time_step(const unsigned int time_step)
{
  timer.enter_subsection("assemble transport");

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
      if (!cell->is_locally_owned()) continue;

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

  transport_matrix.compress(dealii::VectorOperation::add);

  timer.leave_subsection();
  timer.enter_subsection("build system and BCs");

  // Build LHS (M/dt + theta * (A + C)).
  system_matrix.copy_from(mass_matrix);
  system_matrix *= 1.0 / dt;
  system_matrix.add(theta, stiffness_matrix);
  system_matrix.add(theta, transport_matrix);

  // Build RHS ((M/dt - (1-theta) (A + C)) u_old + F).
  dealii::TrilinosWrappers::MPI::BlockVector tmp(block_owned_dofs, MPI_COMM_WORLD);
  system_rhs = forcing_term;
  mass_matrix.vmult(tmp, solution);
  system_rhs.add(1.0 / dt, tmp);
  stiffness_matrix.vmult(tmp, solution);
  system_rhs.add(-(1.0 - theta), tmp);
  transport_matrix.vmult(tmp, solution);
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

  timer.leave_subsection();
  timer.enter_subsection("preconditioner setup");

  // Apply SIMPLE preconditioner.
  SimplePreconditioner preconditioner;
  preconditioner.initialize(system_matrix.block(0,0),
                            system_matrix.block(0,1),
                            system_matrix.block(1,0));

  timer.leave_subsection();
  timer.enter_subsection("GMRES solve");

  // Solve the system.
  ReductionControl solver_control(20000, 1.0e-10, 1.0e-6);
  SolverGMRES<dealii::TrilinosWrappers::MPI::BlockVector>::AdditionalData gmres_data(200);
  gmres_data.right_preconditioning = true;
  SolverGMRES<dealii::TrilinosWrappers::MPI::BlockVector> solver(solver_control, gmres_data);

  pcout << "  Solving the linear system" << std::endl;

  solver.solve(system_matrix, solution, system_rhs, preconditioner);
  timer.leave_subsection();

  pcout << "  t = " << time << ", " << solver_control.last_step() << " GMRES iterations"
        << std::endl;
}

void
NavierStokes::solve()
{
  pcout << "===============================================" << std::endl;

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
    ++time_step;
    time = time_step * dt;

    solution_old = solution;
    solve_time_step(time_step);

    if (time_step % output_every == 0)
      output(time_step);
  }
}


void
NavierStokes::output(const unsigned int &time_step) const
{
  dealii::TimerOutput::Scope timer_section(timer, "output");

  pcout << "===============================================" << std::endl;

  std::vector<std::string> names(dim, "velocity");
  names.push_back("pressure");

  std::vector<DataComponentInterpretation::DataComponentInterpretation>
    interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
  interpretation.push_back(DataComponentInterpretation::component_is_scalar);

  dealii::TrilinosWrappers::MPI::BlockVector solution_ghosted(block_owned_dofs,
                                                              block_relevant_dofs,
                                                              MPI_COMM_WORLD);
  solution_ghosted = solution;

  DataOut<dim> data_out;

  data_out.add_data_vector(dof_handler, solution_ghosted, names, interpretation);
  data_out.build_patches();

  // Use std::filesystem to construct the output file name based on the
  // mesh file name.
  const std::filesystem::path mesh_path(mesh_file_name);
  const std::string base_name = "output-" + mesh_path.stem().string();
  const std::string pvtu_name =
    data_out.write_vtu_with_pvtu_record("./", base_name, time_step, MPI_COMM_WORLD, 5);

  times_and_names.emplace_back(time, pvtu_name);
  if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0){
    std::ofstream pvd_output(base_name + ".pvd");
    DataOutBase::write_pvd_record(pvd_output, times_and_names);
  }

  pcout << "Output written to " << pvtu_name << std::endl;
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