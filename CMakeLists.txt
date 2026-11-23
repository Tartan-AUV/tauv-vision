cmake_minimum_required(VERSION 3.18)
project(tauv_vision LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# nvcc does not understand GCC warning flags, so keep them off .cu sources.
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
                    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(message_filters REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

# ==========================================================================
# CUDA (optional)
# --------------------------------------------------------------------------
# GPU kernels are built when nvcc can be found. Without it everything still
# builds and the C++ nodes run on the CPU backend. Disable explicitly with
# -DTAUV_VISION_ENABLE_CUDA=OFF.
# ==========================================================================
option(TAUV_VISION_ENABLE_CUDA "Build CUDA kernels when a CUDA toolkit is available" ON)

if(TAUV_VISION_ENABLE_CUDA)
  # JetPack and the NVIDIA apt packages put nvcc here but not on PATH.
  if(NOT CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND EXISTS /usr/local/cuda/bin/nvcc)
    set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
  endif()

  # Must be set before enable_language(CUDA), which otherwise picks nvcc's
  # (very old) default. Orin is sm_87. On desktop, build SASS for Turing to
  # Ada and embed sm_89 PTX so newer GPUs can JIT it.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
      set(CMAKE_CUDA_ARCHITECTURES 87)
    else()
      set(CMAKE_CUDA_ARCHITECTURES 75-real 86-real 89)
    endif()
  endif()

  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(TAUV_VISION_HAS_CUDA ON)
    message(STATUS "tauv_vision: CUDA enabled (archs: ${CMAKE_CUDA_ARCHITECTURES})")
  else()
    message(WARNING "tauv_vision: nvcc not found, building CPU-only C++ nodes")
  endif()
endif()

# ==========================================================================
# C++: vision_common
# ==========================================================================
set(VISION_COMMON_SOURCES
  src/vision_common/deprojection.cpp
  src/vision_common/vision_common_node.cpp
)
if(TAUV_VISION_HAS_CUDA)
  list(APPEND VISION_COMMON_SOURCES src/vision_common/deprojection_cuda.cu)
endif()

add_library(vision_common SHARED ${VISION_COMMON_SOURCES})
target_include_directories(vision_common PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(vision_common rclcpp rclcpp_components message_filters sensor_msgs tf2 tf2_ros)
if(TAUV_VISION_HAS_CUDA)
  target_compile_definitions(vision_common PRIVATE TAUV_VISION_HAS_CUDA=1)
  target_link_libraries(vision_common CUDA::cudart)
endif()

rclcpp_components_register_node(vision_common
  PLUGIN "tauv_vision::VisionCommon"
  EXECUTABLE vision_common_node
)

install(TARGETS vision_common
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS vision_common_node RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_deprojection test/test_deprojection.cpp)
  target_link_libraries(test_deprojection vision_common)
endif()

# ==========================================================================
# Python: the tauv_vision package and its node entry points
# ==========================================================================
ament_python_install_package(${PROJECT_NAME})

# Installs lib/tauv_vision/<name>, a launcher that calls <module>.main().
# This replaces setup.py's console_scripts.
function(tauv_vision_add_python_node name module)
  set(launcher "${CMAKE_CURRENT_BINARY_DIR}/python_nodes/${name}")
  file(WRITE "${launcher}"
    "#!/usr/bin/python3\nimport sys\nfrom ${module} import main\nsys.exit(main())\n")
  # Symlink installs point at this file directly, so it must be executable itself.
  file(CHMOD "${launcher}" PERMISSIONS
    OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  install(PROGRAMS "${launcher}" DESTINATION lib/${PROJECT_NAME})
endfunction()

tauv_vision_add_python_node(bannerTask tauv_vision.bannerTask)
tauv_vision_add_python_node(bounds_localization tauv_vision.bounds_localization)
tauv_vision_add_python_node(cloud_crop_box tauv_vision.cloud_crop_box)

# ==========================================================================
# Shared data
# ==========================================================================
foreach(dir launch config configs calibrationFiles weights models)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${dir}")
    install(DIRECTORY ${dir} DESTINATION share/${PROJECT_NAME})
  endif()
endforeach()

ament_export_include_directories(include)
ament_export_libraries(vision_common)
ament_export_dependencies(rclcpp sensor_msgs tf2 tf2_ros)

ament_package()
