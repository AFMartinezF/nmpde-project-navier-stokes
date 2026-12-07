#ifndef CHANNEL_MESH_HPP
#define CHANNEL_MESH_HPP

#include <deal.II/grid/tria.h>

// Geometry of the 2D benchmark (Schaefer & Turek, Benchmark Computations of Laminar Flow Around a Cylinder, section 2.2)
namespace Channel
{
  constexpr double length          = 2.2;
  constexpr double height          = 0.41;
  constexpr double cylinder_x      = 0.2;
  constexpr double cylinder_y      = 0.2;
  constexpr double cylinder_radius = 0.05;

  // Boundary tags, as assigned by deal.II's channel_with_cylinder function
  constexpr dealii::types::boundary_id inlet    = 0;
  constexpr dealii::types::boundary_id outlet   = 1;
  constexpr dealii::types::boundary_id cylinder = 2;
  constexpr dealii::types::boundary_id walls    = 3;
}

// Fill "mesh" (which must be empty) with a triangle mesh of the 2D channel with
// the cylindrical hole. Each extra refinement makes the cells half as large.
void make_channel_mesh_2d(dealii::Triangulation<2> &mesh, const unsigned int n_refinements);

#endif
