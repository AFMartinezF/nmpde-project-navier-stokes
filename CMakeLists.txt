cmake_minimum_required(VERSION 3.12.0)
project(group_project LANGUAGES CXX C)

include(${CMAKE_CURRENT_SOURCE_DIR}/common/cmake-common.cmake)

add_library(NavierStokes STATIC src/NavierStokes.cpp)
deal_ii_setup_target(NavierStokes)

add_executable(execute src/execute.cpp)
target_link_libraries(execute NavierStokes)
deal_ii_setup_target(execute)

add_executable(benchmark src/benchmark.cpp)
target_link_libraries(benchmark NavierStokes)
deal_ii_setup_target(benchmark)
