#include "NavierStokes.hpp"

template <int dim>
void NavierStokes<dim>::setup(){
  dealii::TimerOutput::Scope timer_section(timer, "setup");
  add_time_to("other");

  std::filesystem::create_directories(output_dir);

  pcout << "===============================================" << std::endl;
  pcout << "Initializing the mesh" << std::endl;

  // Every process reads the whole mesh from the file in a temporary object
  dealii::Triangulation<dim> full_mesh;
  dealii::GridIn<dim> grid_in;
  grid_in.attach_triangulation(full_mesh);

  std::ifstream mesh_file(mesh_file_name);
  grid_in.read_msh(mesh_file);

  pcout << "  Number of elements = " << full_mesh.n_active_cells() << std::endl;

  // Count the faces of each boundary and the cells of each material
  std::map<dealii::types::boundary_id, unsigned int> boundary_count;
  std::map<dealii::types::material_id, unsigned int> material_count;

  for (const typename dealii::Triangulation<dim>::active_cell_iterator &cell :
       full_mesh.active_cell_iterators()){
    ++material_count[cell->material_id()];
    for (const typename dealii::Triangulation<dim>::face_iterator &face : cell->face_iterators())
      if (face->at_boundary()) ++boundary_count[face->boundary_id()];
  }

  pcout << "  Boundary IDs (id: #faces)" << std::endl;
  for (const std::pair<const dealii::types::boundary_id, unsigned int> &entry : boundary_count)
    pcout << "    " << entry.first << ": " << entry.second << std::endl;

  pcout << "  Material IDs (id: #cells)" << std::endl;
  for (const std::pair<const dealii::types::material_id, unsigned int> &entry : material_count)
    pcout << "    " << entry.first << ": " << entry.second << std::endl;

  // Split the cells in one part for each process, with few faces between the parts
  // Then each process keeps only its cells and the ones that touch them (ghost cells)
  const unsigned int mpi_size = dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
  dealii::GridTools::partition_triangulation(mpi_size, full_mesh);
  mesh.create_triangulation(
    dealii::TriangulationDescription::Utilities::create_description_from_triangulation(
      full_mesh, MPI_COMM_WORLD));
  pcout << "  Number of processes = " << mpi_size << std::endl;

  pcout << "-----------------------------------------------" << std::endl;
  pcout << "Initializing the finite element space" << std::endl;

  fe_pres = std::make_unique<dealii::FE_SimplexP<dim>>(r);
  fe_vel  = std::make_unique<dealii::FE_SimplexP<dim>>(r + 1);
  fe      = std::make_unique<dealii::FESystem<dim>>(*fe_vel, dim, *fe_pres, 1);

  pcout << "  Degree of velocity                  = " << fe_vel->degree << std::endl;
  pcout << "  velocity DoFs per cell              = " << fe_vel->dofs_per_cell << std::endl;
  pcout << "  Degree of pressure                  = " << fe_pres->degree << std::endl;
  pcout << "  pressure DoFs per cell              = " << fe_pres->dofs_per_cell << std::endl;
  pcout << "  Degree                              = " << fe->degree << std::endl;
  pcout << "  DoFs per cell                       = " << fe->dofs_per_cell << std::endl;

  quadrature = std::make_unique<dealii::QGaussSimplex<dim>>(fe->degree + 1);
  pcout << "  Quadrature points per cell          = " << quadrature->size() << std::endl;

  quadrature_boundary = std::make_unique<dealii::QGaussSimplex<dim - 1>>(fe->degree + 1);
  pcout << "  Quadrature points per boundary cell = " << quadrature_boundary->size() << std::endl;

  pcout << "-----------------------------------------------" << std::endl;
  pcout << "Initializing the DoF handler" << std::endl;

  dof_handler.reinit(mesh);
  dof_handler.distribute_dofs(*fe);

  // Give close numbers to neighbouring DoFs, it makes memory access and the ILU faster
  dealii::DoFRenumbering::Cuthill_McKee(dof_handler);

  // Number all the velocity DoFs first (block 0) and then the pressure DoFs (block 1)
  std::vector<unsigned int> block_component(dim + 1, 0);
  block_component[dim] = 1;
  dealii::DoFRenumbering::component_wise(dof_handler, block_component);

  dofs_per_block = dealii::DoFTools::count_dofs_per_fe_block(dof_handler, block_component);
  pcout << "  Number of DoFs = " << dof_handler.n_dofs() << std::endl;

  // Find the DoFs that this process owns and the ones that it needs to read, for each block
  block_owned_dofs    = dof_handler.locally_owned_dofs().split_by_block(dofs_per_block);
  block_relevant_dofs =
    dealii::DoFTools::extract_locally_relevant_dofs(dof_handler).split_by_block(dofs_per_block);

  pcout << "-----------------------------------------------" << std::endl;
  pcout << "Initializing the linear system" << std::endl;
  pcout << "  Initializing the sparsity pattern" << std::endl;

  // Each velocity component is coupled only with itself and with the pressure, the other entries
  // are always zero and are not stored
  // Warning, a symmetric gradient in the viscous term or a Newton linearization of the transport
  // term would couple the velocity components, then change this table and the transport loop
  dealii::Table<2, dealii::DoFTools::Coupling> coupling(dim + 1, dim + 1);
  coupling.fill(dealii::DoFTools::none);
  for (unsigned int c = 0; c < dim; ++c)
    coupling[c][c] = coupling[c][dim] = coupling[dim][c] = dealii::DoFTools::always;

  // Each process stores the rows of the DoFs that it owns
  const unsigned int mpi_rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  sparsity_pattern.reinit(block_owned_dofs, block_owned_dofs, block_relevant_dofs, MPI_COMM_WORLD);
  dealii::DoFTools::make_sparsity_pattern(dof_handler, coupling, sparsity_pattern,
                                          dealii::AffineConstraints<double>(), false, mpi_rank);
  sparsity_pattern.compress();

  pcout << "  Initializing the system matrix" << std::endl;
  const_system_matrix.reinit(sparsity_pattern);
  transport_matrix.reinit(sparsity_pattern);
  system_matrix.reinit(sparsity_pattern);

  pcout << "  Initializing the system right-hand side" << std::endl;
  system_rhs.reinit(block_owned_dofs, MPI_COMM_WORLD);
  const_system_rhs.reinit(block_owned_dofs, MPI_COMM_WORLD);

  pcout << "  Initializing the solution vectors" << std::endl;
  solution_owned.reinit(block_owned_dofs, MPI_COMM_WORLD);
  solution_old.reinit(block_owned_dofs, MPI_COMM_WORLD);
  solution_two_old.reinit(block_owned_dofs, MPI_COMM_WORLD);
  solution.reinit(block_owned_dofs, block_relevant_dofs, MPI_COMM_WORLD);
  extrapolated_solution.reinit(block_owned_dofs, block_relevant_dofs, MPI_COMM_WORLD);
}

template <int dim>
void NavierStokes<dim>::assemble(){
  dealii::TimerOutput::Scope timer_section(timer, "assemble constant matrices");

  pcout << "===============================================" << std::endl;
  pcout << "  Assembling the constant part of the system matrix and right-hand side" << std::endl;

  // Number of local DoFs and quadrature points for each element
  const unsigned int dofs_per_cell = fe->dofs_per_cell;
  const unsigned int n_q           = quadrature->size();

  dealii::FEValues<dim> fe_values(*fe, *quadrature,
                                  dealii::update_values | dealii::update_gradients |
                                    dealii::update_quadrature_points | dealii::update_JxW_values);

  const dealii::FEValuesExtractors::Vector velocity(0);
  const dealii::FEValuesExtractors::Scalar pressure(dim);

  // Local matrix and vector
  dealii::FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  dealii::Vector<double> cell_rhs(dofs_per_cell);

  // The aYosida preconditioner also needs the velocity mass matrix
  const bool use_yosida = preconditioner_type == Preconditioners::Type::aYosida;

  dealii::TrilinosWrappers::BlockSparseMatrix mass_matrix;
  dealii::FullMatrix<double> cell_mass;

  if (use_yosida){
    mass_matrix.reinit(sparsity_pattern);
    cell_mass.reinit(dofs_per_cell, dofs_per_cell);
  }

  std::vector<dealii::types::global_dof_index> dof_indices(dofs_per_cell);

  // Reset the global matrix and vector, just in case
  const_system_matrix = 0.0;
  const_system_rhs    = 0.0;

  // Assemble the time independent component of the system matrix
  for (const typename dealii::DoFHandler<dim>::active_cell_iterator &cell :
       dof_handler.active_cell_iterators()){
    // Each process works only on its own cells
    if (!cell->is_locally_owned()) continue;

    fe_values.reinit(cell);

    cell_matrix = 0.0;
    cell_rhs    = 0.0;
    if (use_yosida) cell_mass = 0.0;

    for (unsigned int q = 0; q < n_q; ++q){
      const double nu_loc                = nu(fe_values.quadrature_point(q));
      const dealii::Tensor<1, dim> f_loc = f(fe_values.quadrature_point(q));

      for (unsigned int i = 0; i < dofs_per_cell; ++i){
        const dealii::Tensor<2, dim> grad_v = fe_values[velocity].gradient(i, q);
        const double div_v                  = fe_values[velocity].divergence(i, q);
        const dealii::Tensor<1, dim> v      = fe_values[velocity].value(i, q);
        const double q_i                    = fe_values[pressure].value(i, q);

        for (unsigned int j = 0; j < dofs_per_cell; ++j){
          const dealii::Tensor<2, dim> grad_u = fe_values[velocity].gradient(j, q);
          const double div_u                  = fe_values[velocity].divergence(j, q);
          const dealii::Tensor<1, dim> u      = fe_values[velocity].value(j, q);
          const double p_j                    = fe_values[pressure].value(j, q);

          // Stiffness matrix term
          cell_matrix(i, j) += (theta * nu_loc * dealii::scalar_product(grad_u, grad_v) -
                                p_j * div_v - q_i * div_u) * fe_values.JxW(q);

          // Mass matrix term
          const double mass_ij = dealii::scalar_product(u, v) * fe_values.JxW(q);
          cell_matrix(i, j) += mass_ij / dt;

          // Store the unscaled mass matrix for aYosida
          if (use_yosida) cell_mass(i, j) += mass_ij;
        }

        // Forcing term
        cell_rhs(i) += theta * dealii::scalar_product(f_loc, v) * fe_values.JxW(q);
      }
    }

    cell->get_dof_indices(dof_indices);

    const_system_matrix.add(dof_indices, cell_matrix);
    const_system_rhs.add(dof_indices, cell_rhs);
    if (use_yosida) mass_matrix.add(dof_indices, cell_mass);
  }

  // Send the values added to rows of other processes to their owners
  const_system_matrix.compress(dealii::VectorOperation::add);
  const_system_rhs.compress(dealii::VectorOperation::add);
  if (use_yosida) mass_matrix.compress(dealii::VectorOperation::add);

  // Compute dt * M_lumped^{-1} for aYosida
  if (use_yosida){
    const dealii::TrilinosWrappers::SparseMatrix &M = mass_matrix.block(0, 0);
    yosida_weights.reinit(block_owned_dofs[0], MPI_COMM_WORLD);

    for (const dealii::types::global_dof_index i : block_owned_dofs[0]){
      // Finding the end of a row is slow in Trilinos, so it is done only once for each row
      const dealii::TrilinosWrappers::SparseMatrix::const_iterator row_end = M.end(i);
      double row_sum = 0.0;
      for (dealii::TrilinosWrappers::SparseMatrix::const_iterator entry = M.begin(i);
           entry != row_end; ++entry)
        row_sum += std::abs(entry->value());

      AssertThrow(row_sum > 0.0, dealii::ExcMessage("Zero lumped mass matrix entry."));

      yosida_weights[i] = dt / row_sum;
    }
    yosida_weights.compress(dealii::VectorOperation::insert);
  }
}

template <int dim>
void NavierStokes<dim>::assemble_time_step(const unsigned int time_step){
  timer.enter_subsection("assemble transport");

  // Number of local DoFs and quadrature points for each element
  const unsigned int dofs_per_cell = fe->dofs_per_cell;
  const unsigned int n_q           = quadrature->size();

  dealii::FEValues<dim> fe_values(*fe, *quadrature,
                                  dealii::update_values | dealii::update_gradients |
                                    dealii::update_quadrature_points | dealii::update_JxW_values);

  const dealii::FEValuesExtractors::Vector velocity(0);

  dealii::FullMatrix<double> cell_transport(dofs_per_cell, dofs_per_cell);
  dealii::Vector<double> cell_rhs(dofs_per_cell);

  std::vector<dealii::types::global_dof_index> dof_indices(dofs_per_cell);

  // Extrapolated solution 2 u^n - u^(n-1), used to linearize the transport term
  // It is also a better initial guess for GMRES than u^n, so it stays in solution_owned
  solution_owned = solution_old;
  solution_owned *= 2.0;
  solution_owned.add(-1.0, solution_two_old);
  extrapolated_solution = solution_owned;

  // Old velocity and its gradient at the quadrature points of the current cell
  std::vector<dealii::Tensor<1, dim>> w_values(n_q);
  std::vector<dealii::Tensor<2, dim>> w_grad_values(n_q);

  // Extrapolated velocity at the quadrature points of the current cell
  std::vector<dealii::Tensor<1, dim>> z_values(n_q);

  transport_matrix = 0.0;
  system_rhs       = 0.0;

  add_time_to("other");

  // Compute the transport matrix and the time-dependent right-hand side
  for (const typename dealii::DoFHandler<dim>::active_cell_iterator &cell :
       dof_handler.active_cell_iterators()){
    // Each process works only on its own cells
    if (!cell->is_locally_owned()) continue;

    fe_values.reinit(cell);
    add_time_to("shape functions");
    cell_transport = 0.0;
    cell_rhs       = 0.0;

    // The vector solution still has the values of the previous time step
    fe_values[velocity].get_function_values(solution, w_values);
    fe_values[velocity].get_function_gradients(solution, w_grad_values);
    fe_values[velocity].get_function_values(extrapolated_solution, z_values);
    add_time_to("old solution");

    for (unsigned int q = 0; q < n_q; ++q){
      const double nu_loc                    = nu(fe_values.quadrature_point(q));
      const dealii::Tensor<1, dim> f_old_loc = f(fe_values.quadrature_point(q));

      const dealii::Tensor<1, dim> &w      = w_values[q];
      const dealii::Tensor<2, dim> &w_grad = w_grad_values[q];
      const dealii::Tensor<1, dim> &z      = z_values[q];

      for (unsigned int i = 0; i < dofs_per_cell; ++i){
        // Each shape function has only one nonzero component, the pressure ones do not contribute
        const unsigned int component_i = fe->system_to_component_index(i).first;
        if (component_i == dim) continue;

        const dealii::Tensor<1, dim> v      = fe_values[velocity].value(i, q);
        const dealii::Tensor<2, dim> grad_v = fe_values[velocity].gradient(i, q);

        // Transport matrix, only the pairs with the same velocity component are nonzero
        const double v_i = theta * fe_values.shape_value(i, q) * fe_values.JxW(q);
        for (unsigned int j = 0; j < dofs_per_cell; ++j)
          if (fe->system_to_component_index(j).first == component_i)
            cell_transport(i, j) += (fe_values.shape_grad(j, q) * z) * v_i;

        // Old forcing term
        cell_rhs(i) += (1 - theta) * f_old_loc * v * fe_values.JxW(q);

        // Mass term
        cell_rhs(i) += (1.0 / dt) * v * w * fe_values.JxW(q);

        // Diffusion term
        cell_rhs(i) -=
          (1 - theta) * nu_loc * dealii::scalar_product(w_grad, grad_v) * fe_values.JxW(q);

        // Transport term, with w because using z here makes the solution unstable
        cell_rhs(i) -= (1 - theta) * dealii::scalar_product(w_grad * w, v) * fe_values.JxW(q);
      }
    }

    add_time_to("local matrix and rhs");

    cell->get_dof_indices(dof_indices);

    transport_matrix.add(dof_indices, cell_transport);
    system_rhs.add(dof_indices, cell_rhs);
    add_time_to("global matrix and rhs");
  }

  // Send the values added to rows of other processes to their owners
  transport_matrix.compress(dealii::VectorOperation::add);
  system_rhs.compress(dealii::VectorOperation::add);
  add_time_to("global matrix and rhs");

  timer.leave_subsection();
  timer.enter_subsection("build system and BCs");

  // Build the left-hand side (M/dt + theta * (A + C))
  system_matrix.copy_from(const_system_matrix);
  system_matrix.add(1, transport_matrix);

  // Build the right-hand side ((M/dt - (1-theta) (A + C)) u_old + F)
  system_rhs.add(1, const_system_rhs);

  // Apply the boundary conditions, inlet velocity on 1 and zero velocity on the walls
  InletVelocity inlet(time_step * dt, steady);
  dealii::Functions::ZeroFunction<dim> zero(dim + 1);

  std::map<dealii::types::boundary_id, const dealii::Function<dim> *> boundary_functions;

  boundary_functions[1] = &inlet;
  boundary_functions[3] = &zero;
  boundary_functions[4] = &zero;
  boundary_functions[5] = &zero;

  // The front and back walls exist only in the 3D mesh
  if constexpr (dim == 3){
    boundary_functions[6] = &zero;
    boundary_functions[7] = &zero;
  }

  std::map<dealii::types::global_dof_index, double> boundary_values;
  dealii::VectorTools::interpolate_boundary_values(dof_handler, boundary_functions,
                                                   boundary_values, fe->component_mask(velocity));

  dealii::MatrixTools::apply_boundary_values(boundary_values, system_matrix, solution_owned,
                                             system_rhs, false);

  timer.leave_subsection();
}

template <int dim>
template <typename PreconditionerType>
void NavierStokes<dim>::solve_with(
  dealii::SolverGMRES<dealii::TrilinosWrappers::MPI::BlockVector> &solver,
  const PreconditionerType &preconditioner){
  dealii::TimerOutput::Scope timer_section(timer, "GMRES solve");

  // The system matrix, it also measures the time of its products
  struct TimedMatrix {
    const dealii::TrilinosWrappers::BlockSparseMatrix &matrix;
    void vmult(dealii::TrilinosWrappers::MPI::BlockVector &dst,
               const dealii::TrilinosWrappers::MPI::BlockVector &src) const {
      add_time_to("orthogonalization");
      matrix.vmult(dst, src);
      add_time_to("system matrix products");
    }
  };
  add_time_to("other");
  solver.solve(TimedMatrix{system_matrix}, solution_owned, system_rhs, preconditioner);
  add_time_to("orthogonalization");
}

template <int dim>
void NavierStokes<dim>::select_preconditioner_and_solve(
  dealii::SolverGMRES<dealii::TrilinosWrappers::MPI::BlockVector> &solver){
  // Blocks of the system matrix, F for velocity, Bt for pressure gradient, B for divergence
  const dealii::TrilinosWrappers::SparseMatrix &F  = system_matrix.block(0, 0);
  const dealii::TrilinosWrappers::SparseMatrix &Bt = system_matrix.block(0, 1);
  const dealii::TrilinosWrappers::SparseMatrix &B  = system_matrix.block(1, 0);

  // Each case measures the setup of its preconditioner and then calls GMRES
  switch (preconditioner_type){
    case Preconditioners::Type::Identity: {
      solve_with(solver, dealii::PreconditionIdentity());
      break;
    }
    case Preconditioners::Type::aSIMPLE: {
      timer.enter_subsection("preconditioner setup");
      approx_simple.initialize(F, Bt, B);
      timer.leave_subsection();
      solve_with(solver, approx_simple);
      break;
    }
    case Preconditioners::Type::SIMPLE: {
      timer.enter_subsection("preconditioner setup");
      simple.initialize(F, Bt, B);
      timer.leave_subsection();
      solve_with(solver, simple);
      break;
    }
    case Preconditioners::Type::aYosida: {
      timer.enter_subsection("preconditioner setup");
      approx_yosida.initialize(F, Bt, B, yosida_weights);
      timer.leave_subsection();
      solve_with(solver, approx_yosida);
      break;
    }
    default:
      AssertThrow(false, dealii::ExcMessage("Unknown preconditioner."));
  }
}

template <int dim>
void NavierStokes<dim>::solve_time_step(const unsigned int time_step){
  assemble_time_step(time_step);

  // Initialize GMRES, it stops when the residual is 1e-10 or is reduced by a factor 1e-10
  dealii::ReductionControl solver_control(20000, 1.0e-10, 1.0e-10);
  dealii::SolverGMRES<dealii::TrilinosWrappers::MPI::BlockVector>::AdditionalData gmres_data(200);
  gmres_data.right_preconditioning = true;
  dealii::SolverGMRES<dealii::TrilinosWrappers::MPI::BlockVector> solver(solver_control,
                                                                         gmres_data);

  pcout << "  Solving the linear system" << std::endl;
  select_preconditioner_and_solve(solver);

  // Update the copy with the ghost DoFs
  solution = solution_owned;

  pcout << "  t = " << time << ", " << solver_control.last_step() << " GMRES iterations"
        << std::endl;
}

template <int dim>
dealii::Tensor<1, dim> NavierStokes<dim>::compute_forces(
  const dealii::types::boundary_id cylinder_id) const {
  dealii::Tensor<1, dim> forces;

  // Number of quadrature points per face
  const unsigned int n_q = quadrature_boundary->size();

  // Evaluate finite element quantities on boundary faces
  dealii::FEFaceValues<dim> fe_face_values(
    *fe, *quadrature_boundary,
    dealii::update_values | dealii::update_gradients | dealii::update_quadrature_points |
      dealii::update_normal_vectors | dealii::update_JxW_values);

  const dealii::FEValuesExtractors::Vector velocity(0);
  const dealii::FEValuesExtractors::Scalar pressure(dim);

  // Velocity gradients and pressure at the quadrature points of the current face
  std::vector<dealii::Tensor<2, dim>> grad_u(n_q);
  std::vector<double> p(n_q);

  unsigned int cylinder_faces = 0;

  for (const typename dealii::DoFHandler<dim>::active_cell_iterator &cell :
       dof_handler.active_cell_iterators()){
    // Each process works only on its own cells
    if (!cell->is_locally_owned()) continue;

    for (unsigned int face = 0; face < cell->n_faces(); ++face){
      // Only consider the faces of the cylinder
      if (cell->face(face)->at_boundary() && cell->face(face)->boundary_id() == cylinder_id){
        ++cylinder_faces;
        fe_face_values.reinit(cell, face);
        fe_face_values[velocity].get_function_gradients(solution, grad_u);
        fe_face_values[pressure].get_function_values(solution, p);

        // Integrate the pressure and viscous forces over the current face
        for (unsigned int q = 0; q < n_q; ++q){
          // Outward normal of the fluid domain
          const dealii::Tensor<1, dim> normal = fe_face_values.normal_vector(q);
          const double nu_loc                 = nu(fe_face_values.quadrature_point(q));

          const dealii::Tensor<1, dim> pressure_force = p[q] * normal;
          const dealii::Tensor<1, dim> viscous_force =
            -nu_loc * (grad_u[q] + dealii::transpose(grad_u[q])) * normal;

          forces += (pressure_force + viscous_force) * fe_face_values.JxW(q);
        }
      }
    }
  }

  // Add the contributions of all the processes
  cylinder_faces = dealii::Utilities::MPI::sum(cylinder_faces, MPI_COMM_WORLD);
  AssertThrow(cylinder_faces > 0, dealii::ExcMessage("Cylinder boundary ID not found."));

  return dealii::Utilities::MPI::sum(forces, MPI_COMM_WORLD);
}

template <int dim>
void NavierStokes<dim>::output_forces(const unsigned int time_step) const {
  dealii::TimerOutput::Scope timer_section(timer, "forces");

  // For calculating the drag and lift coefficients based on the project descrription
  //const double Re_ref = reference_reynolds();
//
  //// Drag and lift forces
  //const dealii::Tensor<1, dim> forces = compute_forces(cylinder_id);
  //const double FD = forces[0];
  //const double FL = forces[1];
//
  //// Drag and lift coefficients
  //const double ref_area = (dim == 2) ? D : (D * H);
  //const double CD = FD / (U_ref * U_ref * ref_area);
  //const double CL = FL / (U_ref * U_ref * ref_area);

  // For calculating the drag and lift coefficients based on the DFG benchmark
  const double Re_ref = reference_reynolds();

  // Drag and lift forces
  const dealii::Tensor<1, dim> forces = compute_forces(cylinder_id);
  const double FD = forces[0];
  const double FL = forces[1];

  // Drag and lift coefficients (DFG benchmark)
  const double rho = 1.0;
  const double ref_area = (dim == 2) ? D : (D * H);

  const double CD = 2.0 * FD / (rho * U_ref * U_ref * ref_area);
  const double CL = 2.0 * FL / (rho * U_ref * U_ref * ref_area);

  pcout << "  CD = " << CD << ", CL = " << CL << std::endl;

  // Only process 0 writes the file
  if (!pcout.is_active()) return;

  // Create a new CSV file on the first time step, append the results on the next ones
  const std::string force_path = output_dir + "/forces.csv";
  std::ofstream force_file(force_path, time_step == 1 ? std::ios::trunc : std::ios::app);

  AssertThrow(force_file.is_open(), dealii::ExcMessage("Could not open forces.csv"));

  force_file << std::setprecision(12);
  if (time_step == 1) force_file << "time,Re_ref,FD,FL,CD_project,CL_project\n";
  force_file << time << "," << Re_ref << "," << FD << "," << FL << "," << CD << "," << CL << "\n";
}

template <int dim>
void NavierStokes<dim>::solve(){
  pcout << "===============================================" << std::endl;

  // Set up the initial condition
  dealii::VectorTools::interpolate(dof_handler, u0, solution_owned);
  solution = solution_owned;

  time                            = 0.0;
  unsigned int time_step          = 0;
  const unsigned int output_every = 10;

  output(time_step);

  solution_old = solution_owned;

  while (time < T - 0.5 * dt){
    ++time_step;
    time = time_step * dt;

    solution_two_old = solution_old;
    solution_old     = solution_owned;
    solve_time_step(time_step);

    output_forces(time_step);

    if (time_step % output_every == 0) output(time_step);
  }

  // Print the seconds and the percentage of the total time of each part, measured on process 0
  add_time_to("other");
  if (!pcout.is_active()) return;
  double total = 0.0;
  for (const std::pair<const std::string_view, double> &part : part_seconds) total += part.second;
  for (const std::pair<const std::string_view, double> &part : part_seconds)
    if (part.first != "other")
      std::printf("  part %-22s %8.2f s %5.1f%%\n", part.first.data(), part.second,
                  100.0 * part.second / total);
}

template <int dim>
void NavierStokes<dim>::output(const unsigned int &time_step) const {
  dealii::TimerOutput::Scope timer_section(timer, "output");

  pcout << "===============================================" << std::endl;

  // The first dim components are the velocity vector and the last one is the pressure
  std::vector<std::string> names(dim, "velocity");
  names.push_back("pressure");

  std::vector<dealii::DataComponentInterpretation::DataComponentInterpretation> interpretation(
    dim, dealii::DataComponentInterpretation::component_is_part_of_vector);
  interpretation.push_back(dealii::DataComponentInterpretation::component_is_scalar);

  dealii::DataOut<dim> data_out;
  data_out.add_data_vector(dof_handler, solution, names, interpretation);
  data_out.build_patches();

  // The output files are named after the mesh file
  const std::filesystem::path mesh_path(mesh_file_name);
  const std::string base_name = "output-" + mesh_path.stem().string();
  const std::string vtu_name =
    base_name + "_" + dealii::Utilities::int_to_string(time_step, 5) + ".vtu";

  // All the processes write their part of the solution in the same file
  data_out.write_vtu_in_parallel(output_dir + "/" + vtu_name, MPI_COMM_WORLD);

  // The pvd file lists all the outputs with their times, only process 0 writes it
  if (pcout.is_active()){
    times_and_names.emplace_back(time, vtu_name);
    std::ofstream pvd_output(output_dir + "/" + base_name + ".pvd");
    dealii::DataOutBase::write_pvd_record(pvd_output, times_and_names);
  }

  pcout << "Output written to " << vtu_name << std::endl;
}

template class NavierStokes<2>;
template class NavierStokes<3>;
