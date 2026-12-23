#include "NavierStokes.hpp"

template <int dim>
void
NavierStokes<dim>::setup()
{
  dealii::TimerOutput::Scope timer_section(timer, "setup");

  // Process 0 creates the output directory, the others wait until it exists
  if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0){
    std::filesystem::create_directories(output_dir);
  }
  MPI_Barrier(MPI_COMM_WORLD);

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
    const_system_matrix.reinit(sparsity_pattern);
    transport_matrix.reinit(sparsity_pattern);
    system_matrix.reinit(sparsity_pattern);

    pcout << "  Initializing the system right-hand side" << std::endl;
    system_rhs.reinit(block_owned_dofs, MPI_COMM_WORLD);
    const_system_rhs.reinit(block_owned_dofs, MPI_COMM_WORLD);
    pcout << "  Initializing the solution vectors" << std::endl;
    solution.reinit(block_owned_dofs, MPI_COMM_WORLD);
    solution_old.reinit(block_owned_dofs, MPI_COMM_WORLD);
    solution_two_old.reinit(block_owned_dofs, MPI_COMM_WORLD);
  }
}

template <int dim>
void
NavierStokes<dim>::assemble()
{
  dealii::TimerOutput::Scope timer_section(timer, "assemble constant matrices");

  pcout << "===============================================" << std::endl;

  pcout << "  Assembling the constant part of the system matrix and right-hand side" << std::endl;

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
  FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  Vector<double>     cell_rhs(dofs_per_cell);

  // For yosida preconditioner, we need to assemble the velocity mass matrix
  const bool use_yosida =
    preconditioner_type == Preconditioners::Type::aYosida;

  TrilinosWrappers::BlockSparseMatrix mass_matrix;
  FullMatrix<double> cell_mass;

  if (use_yosida)
  {
    mass_matrix.reinit(sparsity_pattern);
    cell_mass.reinit(dofs_per_cell, dofs_per_cell);
  }


  std::vector<types::global_dof_index> dof_indices(dofs_per_cell);

  // Reset the global matrix and vector, just in case.
  const_system_matrix = 0.0;
  const_system_rhs    = 0.0;

  // Assemble the time independent component of the system matrix
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      if (!cell->is_locally_owned()) continue;

      fe_values.reinit(cell);

      cell_matrix = 0.0;
      cell_rhs    = 0.0;

      if (use_yosida)
        cell_mass = 0.0;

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

                  // Stiffness matrix term
                  cell_matrix(i, j) += (theta * nu_loc * scalar_product(grad_u, grad_v) -
                                           p_j * div_v -
                                           q_i * div_u) *
                                           fe_values.JxW(q);

                  // Mass matrix term
                  // Velocity mass matrix contribution.
                  const double mass_ij =
                      scalar_product(u, v) * fe_values.JxW(q);

                  // Contribution to the system matrix.
                  cell_matrix(i, j) += mass_ij / dt;

                  // Store the unscaled mass matrix for aYosida.
                  if (use_yosida)
                    cell_mass(i, j) += mass_ij;
                }

              // Forcing term
              cell_rhs(i) += theta * scalar_product(f_loc, v) * fe_values.JxW(q);
            }
        }

      cell->get_dof_indices(dof_indices);

      const_system_matrix.add(dof_indices, cell_matrix);
      const_system_rhs.add(dof_indices, cell_rhs);
      if (use_yosida)
        mass_matrix.add(dof_indices, cell_mass);
    }

  const_system_matrix.compress(dealii::VectorOperation::add);
  const_system_rhs.compress(dealii::VectorOperation::add);

  // Added for Yosida preonditioner,
  // Compute dt * M_lumped^{-1} for aYosida.
  if (use_yosida)
  {
    mass_matrix.compress(VectorOperation::add);

    const auto &M = mass_matrix.block(0, 0);
    const auto owned_u = M.locally_owned_range_indices();

    yosida_weights.reinit(owned_u, M.get_mpi_communicator());

    for (const auto i : owned_u)
    {
      double row_sum = 0.0;

      for (auto entry = M.begin(i); entry != M.end(i); ++entry)
        row_sum += std::abs(entry->value());

      AssertThrow(row_sum > 0.0,
                  ExcMessage("Zero lumped mass matrix entry."));

      yosida_weights[i] = dt / row_sum;
    }

    yosida_weights.compress(VectorOperation::insert);
  }
}

template <int dim>
void
NavierStokes<dim>::assemble_time_step(const unsigned int time_step)
{
  timer.enter_subsection("assemble transport");

  const unsigned int dofs_per_cell = fe->dofs_per_cell;

  // Number of quadrature points for each element.
  const unsigned int n_q = quadrature->size();

  FEValues<dim> fe_values(*fe,
                          *quadrature,
                          update_values | update_gradients |
                            update_quadrature_points | update_JxW_values);

  const FEValuesExtractors::Vector velocity(0);

  FullMatrix<double> cell_transport(dofs_per_cell, dofs_per_cell);
  Vector<double> cell_rhs(dofs_per_cell);

  std::vector<types::global_dof_index> dof_indices(dofs_per_cell);

  // Extrapolated velocity 2 u^n - u^(n-1), used to linearize the transport term
  dealii::TrilinosWrappers::MPI::BlockVector interpolated_transport(block_owned_dofs,
                                                                    MPI_COMM_WORLD);
  interpolated_transport = solution_old;
  interpolated_transport *= 2.0;
  interpolated_transport.add(-1.0, solution_two_old);

  // Ghosted copies, needed to evaluate the vectors on the cells at the process boundaries
  dealii::TrilinosWrappers::MPI::BlockVector solution_old_ghosted(block_owned_dofs,
                                                                  block_relevant_dofs,
                                                                  MPI_COMM_WORLD);
  dealii::TrilinosWrappers::MPI::BlockVector interpolated_ghosted(block_owned_dofs,
                                                                  block_relevant_dofs,
                                                                  MPI_COMM_WORLD);
  solution_old_ghosted = solution_old;
  interpolated_ghosted = interpolated_transport;

  // Old velocity at the quadrature points of the current cell.
  std::vector<Tensor<1, dim>> w_values(n_q);
  std::vector<Tensor<2, dim>> w_grad_values(n_q);

  // Interpolated velocity at the quadrature points of the current cell.
  std::vector<Tensor<1, dim>> z_values(n_q);

  transport_matrix = 0.0;
  system_rhs       = 0.0;

  // Compute the Transport matrix and the time-dependent RHS components.
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      if (!cell->is_locally_owned()) continue;

      fe_values.reinit(cell);
      cell_transport = 0.0;
      cell_rhs       = 0.0;

      fe_values[velocity].get_function_values(solution_old_ghosted, w_values);
      fe_values[velocity].get_function_gradients(solution_old_ghosted, w_grad_values);
      fe_values[velocity].get_function_values(interpolated_ghosted, z_values);

      for (unsigned int q = 0; q < n_q; ++q)
        {
          const double         nu_loc    = nu(fe_values.quadrature_point(q));
          const Tensor<1, dim> f_old_loc = f(fe_values.quadrature_point(q));

          const Tensor<1, dim> &w      = w_values[q];
          const Tensor<2, dim> &w_grad = w_grad_values[q];
          const Tensor<1, dim> &z      = z_values[q];

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
              const Tensor<1, dim> v      = fe_values[velocity].value(i, q);
              const Tensor<2, dim> grad_v = fe_values[velocity].gradient(i, q);

              for (unsigned int j = 0; j < dofs_per_cell; ++j)
                {
                  const Tensor<2, dim> grad_u = fe_values[velocity].gradient(j, q);

                  // Transport matrix.
                  cell_transport(i, j) += theta * scalar_product(grad_u * z, v) * fe_values.JxW(q);
                }

              // Old forcing term.
              cell_rhs(i) += (1 - theta) * f_old_loc * v * fe_values.JxW(q);

              // Mass rhs term.
              cell_rhs(i) += (1.0 / dt) * v * w * fe_values.JxW(q);

              // Diffusion rhs term.
              cell_rhs(i) -= (1 - theta) * nu_loc * scalar_product(w_grad, grad_v) *
                             fe_values.JxW(q);

              // Transport rhs term.
              cell_rhs(i) -= (1 - theta) * scalar_product(w_grad * w, v) * fe_values.JxW(q);
            }
        }

      cell->get_dof_indices(dof_indices);

      transport_matrix.add(dof_indices, cell_transport);
      system_rhs.add(dof_indices, cell_rhs);
    }

  transport_matrix.compress(dealii::VectorOperation::add);
  system_rhs.compress(dealii::VectorOperation::add);

  timer.leave_subsection();
  timer.enter_subsection("build system and BCs");

  // Build the LHS (M/dt + theta * (A + C)).
  system_matrix.copy_from(const_system_matrix);
  system_matrix.add(1, transport_matrix);

  // Build RHS ((M/dt - (1-theta) (A + C)) u_old + F).
  system_rhs.add(1, const_system_rhs);

  // Apply boundary conditions.
  InletVelocity inlet(time_step * dt);
  Functions::ZeroFunction<dim> zero(dim+1);

  std::map<types::boundary_id, const Function<dim> *> boundary_functions;
  boundary_functions[1] = &inlet;
  boundary_functions[3] = &zero;
  boundary_functions[4] = &zero;
  boundary_functions[5] = &zero;

  if constexpr (dim == 3)
  {
    // Match the front/back wall physical surface tags in your 3D .msh file
    boundary_functions[6] = &zero;
    boundary_functions[7] = &zero;
  }

  std::map<types::global_dof_index, double> boundary_values;
  VectorTools::interpolate_boundary_values(dof_handler,
                                           boundary_functions,
                                           boundary_values,
                                           fe->component_mask(velocity));

  MatrixTools::apply_boundary_values(
    boundary_values, system_matrix, solution, system_rhs, false);

  timer.leave_subsection();
}

template <int dim>
void
NavierStokes<dim>::select_preconditioner_and_solve(
    SolverGMRES<TrilinosWrappers::MPI::BlockVector> &solver)
{
  switch (preconditioner_type)
  {
    // No preconditioning.
    case Preconditioners::Type::Identity:
    {
      PreconditionIdentity preconditioner;

      timer.enter_subsection("GMRES solve");

      solver.solve(system_matrix, solution,
                   system_rhs, preconditioner);

      timer.leave_subsection();

      break;
    }

    // Approximate SIMPLE.
    case Preconditioners::Type::aSIMPLE:
    {
      timer.enter_subsection("preconditioner setup new");

      Preconditioners::ApproxSimplePreconditioner preconditioner;

      preconditioner.initialize(
          system_matrix.block(0,0),
          system_matrix.block(0,1),
          system_matrix.block(1,0));

      timer.leave_subsection();

      timer.enter_subsection("GMRES solve");

      solver.solve(system_matrix, solution,
                   system_rhs, preconditioner);

      timer.leave_subsection();

      break;
    }

    // Approximate SIMPLE with Schwarz.
    case Preconditioners::Type::aSIMPLE_Schwarz:
    {
      timer.enter_subsection("preconditioner setup new");

      Preconditioners::ApproxSimplePreconditionerSchwarz preconditioner;

      preconditioner.initialize(
          system_matrix.block(0,0),
          system_matrix.block(0,1),
          system_matrix.block(1,0));

      timer.leave_subsection();

      timer.enter_subsection("GMRES solve");

      solver.solve(system_matrix, solution,
                   system_rhs, preconditioner);

      timer.leave_subsection();

      break;
    }

    // SIMPLE
    case Preconditioners::Type::SIMPLE:
    {
      timer.enter_subsection("preconditioner setup new");

      Preconditioners::SimplePreconditioner preconditioner;

      preconditioner.initialize(
          system_matrix.block(0,0),
          system_matrix.block(0,1),
          system_matrix.block(1,0));

      timer.leave_subsection();

      timer.enter_subsection("GMRES solve");

      solver.solve(system_matrix, solution,
                   system_rhs, preconditioner);

      timer.leave_subsection();

      break;
    }

    // Approximate Yosida.
    case Preconditioners::Type::aYosida:
    {
      timer.enter_subsection("preconditioner setup");
    
      Preconditioners::ApproxYosidaPreconditioner preconditioner;
    
      preconditioner.initialize(
          system_matrix.block(0,0),
          system_matrix.block(0,1),
          system_matrix.block(1,0),
          yosida_weights);
      
      timer.leave_subsection();
      
      timer.enter_subsection("GMRES solve");
      
      solver.solve(system_matrix, solution,
                   system_rhs, preconditioner);
      
      timer.leave_subsection();
      
      break;
    }

    default:
      AssertThrow(false, ExcMessage("Unknown preconditioner."));
  }
}

template <int dim>
void
NavierStokes<dim>::solve_time_step(const unsigned int time_step)
{
  // Assemble the linear system.
  assemble_time_step(time_step);

  // Initialize GMRES.
  ReductionControl solver_control(20000, 1.0e-10, 1.0e-10);

  SolverGMRES<TrilinosWrappers::MPI::BlockVector>
      ::AdditionalData gmres_data(200);

  gmres_data.right_preconditioning = true;

  SolverGMRES<TrilinosWrappers::MPI::BlockVector>
      solver(solver_control, gmres_data);

  // Select preconditioner and solve.
  pcout << "  Solving the linear system" << std::endl;

  select_preconditioner_and_solve(solver);

  // Print solver statistics.
  pcout << "  t = " << time
        << ", " << solver_control.last_step()
        << " GMRES iterations" << std::endl;
}

// Function for computing forces on the cylinder boundary
template <int dim>
Tensor<1, dim>
NavierStokes<dim>::compute_forces(const types::boundary_id cylinder_id) const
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

  // Ghosted copy of the solution, needed to evaluate it on the cells at the process boundaries
  dealii::TrilinosWrappers::MPI::BlockVector solution_ghosted(block_owned_dofs,
                                                              block_relevant_dofs,
                                                              MPI_COMM_WORLD);
  solution_ghosted = solution;

  // Storage for velocity gradients and pressure.
  std::vector<Tensor<2, dim>> grad_u(n_q);
  std::vector<double> p(n_q);

  unsigned int cylinder_faces = 0;

  // Loop over the cells owned by this process, each cell is owned by exactly one process.
  for (const auto &cell : dof_handler.active_cell_iterators())
  {
    if (!cell->is_locally_owned()) continue;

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
        fe_face_values[velocity].get_function_gradients(solution_ghosted, grad_u);
        fe_face_values[pressure].get_function_values(solution_ghosted, p);

        // Integrate over the current face.
        for (unsigned int q = 0; q < n_q; ++q)
        {
          // Outward normal of the fluid domain.
          const Tensor<1, dim> normal = fe_face_values.normal_vector(q);

          // Local viscosity.
          const double nu_loc = nu(fe_face_values.quadrature_point(q));

          // Pressure contribution.
          const Tensor<1, dim> pressure_force = p[q] * normal;

          // Viscous contribution.
          const Tensor<1, dim> viscous_force =
            -nu_loc * (grad_u[q] + transpose(grad_u[q])) * normal;

          // Add contribution to the total force.
          forces += (pressure_force + viscous_force) * fe_face_values.JxW(q);
        }
      }
    }
  }

  // Add the contributions of all the processes
  forces         = Utilities::MPI::sum(forces, MPI_COMM_WORLD);
  cylinder_faces = Utilities::MPI::sum(cylinder_faces, MPI_COMM_WORLD);

  AssertThrow(cylinder_faces > 0, ExcMessage("Cylinder boundary ID not found."));

  return forces;
}

template <int dim>
void
NavierStokes<dim>::output_forces(const unsigned int time_step) const
{
  dealii::TimerOutput::Scope timer_section(timer, "forces");

  // Calculate the reference Reynolds number.
  const double Re_ref = reference_reynolds();

  // Calculate drag and lift forces, all the processes take part in the computation.
  const Tensor<1, dim> forces = compute_forces(cylinder_id);

  const double FD = forces[0];
  const double FL = forces[1];

  // Calculate drag and lift coefficients.
  const double ref_area = (dim == 2) ? D : (D * H);
  const double CD = FD / (U_ref * U_ref * ref_area);
  const double CL = FL / (U_ref * U_ref * ref_area);

  // Only the process 0 writes the file
  if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0){
    // Create a new CSV file on the first time step, append results on subsequent time steps.
    const std::string force_path = output_dir + "/forces.csv";
    std::ofstream force_file(force_path, time_step == 1 ? std::ios::trunc : std::ios::app);

    AssertThrow(force_file.is_open(), ExcMessage("Could not open forces.csv"));

    force_file << std::setprecision(12);

    // Write column names only once.
    if (time_step == 1)
      force_file << "time,Re_ref,FD,FL,CD_project,CL_project\n";

    // Write results.
    force_file << time << "," << Re_ref << "," << FD << "," << FL << "," << CD << ","
               << CL << "\n";
  }

  // Print results to terminal.
  pcout << "  CD = " << CD << ", CL = " << CL << std::endl;
}

template <int dim>
void
NavierStokes<dim>::solve()
{
  pcout << "===============================================" << std::endl;

  // Set up the initial condition.
  VectorTools::interpolate(dof_handler, u0, solution);

  time                            = 0.0;
  unsigned int time_step          = 0;
  const unsigned int output_every = 10;

  output(time_step);

  solution_old = solution;

  while (time < T - 0.5 * dt)
  {
    ++time_step;
    time = time_step * dt;

    solution_two_old = solution_old;
    solution_old     = solution;
    solve_time_step(time_step);

    output_forces(time_step);

    if (time_step % output_every == 0)
      output(time_step);
  }
}

template <int dim>
void
NavierStokes<dim>::output(const unsigned int &time_step) const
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
    data_out.write_vtu_with_pvtu_record(output_dir + "/", base_name, time_step, MPI_COMM_WORLD, 5);

  times_and_names.emplace_back(time, pvtu_name);
  if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0){
    std::ofstream pvd_output(output_dir + "/" + base_name + ".pvd");
    DataOutBase::write_pvd_record(pvd_output, times_and_names);
  }

  pcout << "Output written to " << pvtu_name << std::endl;
}

template class NavierStokes<2>;
template class NavierStokes<3>;