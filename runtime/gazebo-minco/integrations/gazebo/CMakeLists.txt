cmake_minimum_required(VERSION 3.16)
project(microfly_gazebo LANGUAGES CXX)

# 本地 Gazebo Harmonic 的版本组合；不混用 Classic 或其他大版本 ABI。
find_package(gz-sim8 REQUIRED)
find_package(gz-plugin2 REQUIRED COMPONENTS register)
find_package(gz-transport13 REQUIRED)
find_package(gz-msgs10 REQUIRED)

add_library(microfly-ground-truth SHARED ground_truth.cc)
target_compile_features(microfly-ground-truth PRIVATE cxx_std_17)
target_link_libraries(microfly-ground-truth PRIVATE
  gz-sim8::gz-sim8 gz-plugin2::register gz-transport13::gz-transport13 gz-msgs10::gz-msgs10)
install(TARGETS microfly-ground-truth LIBRARY DESTINATION lib)

add_library(microfly-episode-reset SHARED episode_reset.cc)
target_compile_features(microfly-episode-reset PRIVATE cxx_std_17)
target_link_libraries(microfly-episode-reset PRIVATE
  gz-sim8::gz-sim8 gz-plugin2::register gz-transport13::gz-transport13 gz-msgs10::gz-msgs10)
install(TARGETS microfly-episode-reset LIBRARY DESTINATION lib)
