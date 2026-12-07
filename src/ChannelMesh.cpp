#include "ChannelMesh.hpp"

#include <deal.II/grid/grid_generator.h>

void make_channel_mesh_2d(dealii::Triangulation<2> &mesh, const unsigned int n_refinements){
  dealii::Triangulation<2> quad_mesh; // Creates empty mesh with deal.II's built-in function
  dealii::GridGenerator::channel_with_cylinder(quad_mesh,
                                               /* shell_region_width = */ 0.03,
                                               /* n_shells = */ 1,
                                               /* skewness = */ 2.0, //not used with 1 ring (leaving default value 2)
                                               /* colorize = */ true);

  // Refine mesh cutting each quad in 4, deal.II knows the cylinder is a circle, so the new points are placed on it
  quad_mesh.refine_global(n_refinements);

  // Keep only the finest cells, forgetting the refinement history (just as precaution)
  dealii::Triangulation<2> flat_mesh;
  dealii::GridGenerator::flatten_triangulation(quad_mesh, flat_mesh);

  // Split each quad cell into triangles. Boundary tags are kept.
  dealii::GridGenerator::convert_hypercube_to_simplex_mesh(flat_mesh, mesh);

  // The splitting adds points halfway along straight edges, so those on the
  // cylinder end up slightly inside the circle. Push them back onto it

  const dealii::Point<2> center(Channel::cylinder_x, Channel::cylinder_y);

  // Visit every triangle of the mesh, one at a time
  for (const dealii::Triangulation<2>::active_cell_iterator &cell : mesh.active_cell_iterators()){
    
      // Visit the 3 edges of this triangle (f = 0, 1, 2)
      for (const unsigned int f : cell->face_indices()){

          const dealii::Triangulation<2>::face_iterator face = cell->face(f);

          // We only care about edges on the cylinder. If the edge is not on the boundary, or its
          // tag is not the cylinder's, "continue" skips it and goes to the next edge.
          if (!face->at_boundary() || face->boundary_id() != Channel::cylinder) continue;

          // Visit the 2 end points of this cylinder edge (v = 0, 1)
          for (const unsigned int v : face->vertex_indices()){

              // Arrow going from the cylinder center to the point
              const dealii::Tensor<1, 2> direction = face->vertex(v) - center;

              // Move the point: same direction from the center, but at a distance of exactly one radius
              face->vertex(v) = center + (Channel::cylinder_radius / direction.norm()) * direction;
            }
        }
    }
}
