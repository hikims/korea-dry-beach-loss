cmake_minimum_required(VERSION 3.20)
project(coast_cpp CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
# Bit-for-bit agreement with the former numba code:
#   -ffp-contract=off           no fused multiply-add
#   -fno-builtin-sin/cos        clang would otherwise fuse sin(x), cos(x) into __sincos, which differs from libm by 1 ulp
#   (no -ffast-math)
add_compile_options(-ffp-contract=off -fno-builtin-sin -fno-builtin-cos -Wall -Wno-sign-compare)

find_package(TBB REQUIRED)
find_package(ZLIB REQUIRED)

# shared core: src/*.cpp
file(GLOB CORE_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cpp)
add_library(coastcore STATIC ${CORE_SRC})
target_include_directories(coastcore PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(coastcore PUBLIC TBB::tbb ZLIB::ZLIB)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

# core tools: apps/core_*.cpp
file(GLOB CORE_APPS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/apps/core_*.cpp)
foreach(src ${CORE_APPS})
  get_filename_component(name ${src} NAME_WE)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE coastcore)
endforeach()

# areas (one per research folder): library src/<area>/*.cpp, drivers apps/<area>_*.cpp -> bin/<area>_*
set(COAST_AREAS "code;calibration;projection" CACHE STRING "areas to build")
foreach(area ${COAST_AREAS})
  file(GLOB AREA_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/${area}/*.cpp)
  if(AREA_SRC)
    add_library(coast_${area} STATIC ${AREA_SRC})
    target_link_libraries(coast_${area} PUBLIC coastcore)
    set(area_lib coast_${area})
  else()
    set(area_lib coastcore)
  endif()
  file(GLOB AREA_APPS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/apps/${area}_*.cpp)
  foreach(src ${AREA_APPS})
    get_filename_component(name ${src} NAME_WE)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE ${area_lib})
  endforeach()
endforeach()
