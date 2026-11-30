cmake_minimum_required(VERSION 3.19)
project(microfly_gcopter LANGUAGES CXX)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 2.12 CONFIG REQUIRED)
find_package(Git REQUIRED)
set(GCOPTER_SOURCE_DIR "" CACHE PATH "Pinned official GCOPTER checkout")
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${GCOPTER_SOURCE_DIR}" rev-parse HEAD
  OUTPUT_VARIABLE source_commit OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)

# 官方比较器漏写 const，现代 C++ 标准库无法实例化 std::set。
# 只在构建目录修正这个声明；上游源码与优化算法保持原样。
file(READ "${GCOPTER_SOURCE_DIR}/gcopter/include/gcopter/geo_utils.hpp" geometry_header)
string(REPLACE "const Eigen::Vector3d &r)" "const Eigen::Vector3d &r) const" geometry_header "${geometry_header}")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/include/gcopter")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/include/gcopter/geo_utils.hpp" "${geometry_header}")

# Reproducible fixed-altitude MINCO extension. Keep the upstream checkout intact;
# an incompatible upstream header fails configuration instead of silently omitting it.
find_program(PATCH_EXECUTABLE patch REQUIRED)
configure_file("${GCOPTER_SOURCE_DIR}/gcopter/include/gcopter/gcopter.hpp"
  "${CMAKE_CURRENT_BINARY_DIR}/include/gcopter/gcopter.hpp" COPYONLY)
execute_process(COMMAND "${PATCH_EXECUTABLE}" -p1 -i "${CMAKE_CURRENT_SOURCE_DIR}/fixed_altitude.patch"
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/include" COMMAND_ERROR_IS_FATAL ANY)

pybind11_add_module(microfly_gcopter_native planner.cc)
target_compile_features(microfly_gcopter_native PRIVATE cxx_std_17)
target_include_directories(microfly_gcopter_native PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/include"
  "${GCOPTER_SOURCE_DIR}/gcopter/include" "${GCOPTER_SOURCE_DIR}/gcopter/include/gcopter")
target_compile_definitions(microfly_gcopter_native PRIVATE MICROFLY_GCOPTER_COMMIT="${source_commit}")
target_link_libraries(microfly_gcopter_native PRIVATE Eigen3::Eigen)
install(TARGETS microfly_gcopter_native LIBRARY DESTINATION .)
