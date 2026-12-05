cmake_minimum_required(VERSION 3.8)

project(warehouse_simulation)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY
    launch
    worlds
    models
    config
    urdf
    meshes
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
