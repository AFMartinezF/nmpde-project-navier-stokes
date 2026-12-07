cmake_minimum_required(VERSION 3.12.0)
project(navier_stokes LANGUAGES CXX C)

# Shared build settings (compiler, MPI, Boost, deal.II), taken from the labs
include(common/cmake-common.cmake)

# Creates the benchmark mesh, prints some checks and saves it for ParaView
add_executable(mesh-test src/mesh-test.cpp src/ChannelMesh.cpp)
deal_ii_setup_target(mesh-test)

# Solves the Stokes problem on the benchmark mesh
add_executable(stokes src/stokes-main.cpp src/Stokes.cpp src/ChannelMesh.cpp)
deal_ii_setup_target(stokes)
