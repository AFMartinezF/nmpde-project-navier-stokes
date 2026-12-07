#include <deal.II/base/numbers.h>

#include <deal.II/grid/grid_out.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>

#include "ChannelMesh.hpp"

// Build the three mesh levels, check each one and save it for ParaView
int main(){

  // Exact area of the fluid region: rectangle minus the circular hole
  const double exact_area = Channel::length * Channel::height - dealii::numbers::PI * Channel::cylinder_radius * Channel::cylinder_radius;

  // Front and back points of the cylinder, where the pressure difference is measured
  const dealii::Point<2> front(0.15, 0.2);
  const dealii::Point<2> back(0.25, 0.2);

  // Level = number of refinements: 0 coarse, 1 medium, 2 fine
  for (unsigned int level = 0; level < 3; ++level){

    dealii::Triangulation<2> mesh;
    make_channel_mesh_2d(mesh, level);

    // Results of the checks, restarted for each level
    double area = 0.0;
    double smallest_angle = std::numeric_limits<double>::max(); // Starts huge so any real angle replaces it
    unsigned int n_inverted = 0;
    bool has_front_vertex = false;
    bool has_back_vertex = false;
    std::map<dealii::types::boundary_id, unsigned int> edges_per_tag; // Table: boundary tag -> number of edges

    // Visit every triangle of the mesh
    for (const dealii::Triangulation<2>::active_cell_iterator &cell : mesh.active_cell_iterators()){

      // Area from two sides of the triangle, negative or zero means the triangle is folded over
      const dealii::Tensor<1, 2> a = cell->vertex(1) - cell->vertex(0);
      const dealii::Tensor<1, 2> b = cell->vertex(2) - cell->vertex(0);
      const double signed_area = 0.5 * (a[0] * b[1] - a[1] * b[0]);

      if (signed_area <= 0.0) ++n_inverted;
      area += signed_area;

      // Visit the 3 corners of this triangle
      for (unsigned int i = 0; i < 3; ++i){

        // Angle at corner i, between the two sides that go to the other two corners
        const dealii::Tensor<1, 2> e1 = cell->vertex((i + 1) % 3) - cell->vertex(i);
        const dealii::Tensor<1, 2> e2 = cell->vertex((i + 2) % 3) - cell->vertex(i);
        const double angle = std::acos((e1 * e2) / (e1.norm() * e2.norm())) * 180.0 / dealii::numbers::PI; // In degrees
        smallest_angle = std::min(smallest_angle, angle);

        // Is this corner the front or back point? (1e-10 allows for rounding errors)
        if (cell->vertex(i).distance(front) < 1e-10) has_front_vertex = true;
        if (cell->vertex(i).distance(back) < 1e-10) has_back_vertex = true;
      }

      // Count the boundary edges of this triangle, grouped by tag
      for (const unsigned int f : cell->face_indices()){
        if (cell->face(f)->at_boundary()) ++edges_per_tag[cell->face(f)->boundary_id()];
      }
    }

    // Print the results of this level
    std::cout << "===== Level " << level << " =====" << std::endl;
    std::cout << "  Triangles          = " << mesh.n_active_cells() << std::endl;
    std::cout << "  Points             = " << mesh.n_used_vertices() << std::endl;

    // entry.first is the tag, entry.second is the number of edges with that tag
    for (const std::pair<const dealii::types::boundary_id, unsigned int> &entry : edges_per_tag){
      std::cout << "  Edges with tag " << static_cast<int>(entry.first) << "   = " << entry.second << std::endl;
    }

    std::cout << "  Inverted triangles = " << n_inverted << std::endl;
    std::cout << "  Smallest angle     = " << smallest_angle << " degrees" << std::endl;
    std::cout << "  Area - exact area  = " << area - exact_area << std::endl;
    std::cout << "  Front point is a vertex: " << (has_front_vertex ? "yes" : "NO") << std::endl;
    std::cout << "  Back point is a vertex:  " << (has_back_vertex ? "yes" : "NO") << std::endl;

    // Save the mesh to open it in ParaView
    const std::string file_name = "mesh-" + std::to_string(level) + ".vtk";
    std::ofstream file(file_name);
    dealii::GridOut().write_vtk(mesh, file);
    std::cout << "  Written to " << file_name << std::endl;
  }

  return 0;
}
