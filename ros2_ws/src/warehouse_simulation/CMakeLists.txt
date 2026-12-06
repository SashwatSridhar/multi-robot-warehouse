cmake_minimum_required(VERSION 3.8)
project(warehouse_simulation)

find_package(ament_cmake REQUIRED)

# Everything the demo needs at run time is installed under
#   install/warehouse_simulation/share/warehouse_simulation/
# (launch/, worlds/, models/, config/, urdf/, meshes/)
install(
  DIRECTORY launch worlds models config urdf meshes
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
