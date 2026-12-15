cmake_minimum_required(VERSION 4.4)
project(wave_renderer)

if (CMAKE_VERSION VERSION_LESS 3.18)
  set(DEV_MODULE Development)
else()
  set(DEV_MODULE Development.Module)
endif()

find_package(Python COMPONENTS Interpreter ${DEV_MODULE} REQUIRED)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

# Detect the installed nanobind package and import it into CMake
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_DIR)

find_package(Arrow REQUIRED)
find_package(Parquet REQUIRED)
find_package(FLAC)
find_package(nanobind CONFIG REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW REQUIRED IMPORTED_TARGET fftw3f)

add_library(wave_renderer)
target_sources(wave_renderer PRIVATE decoder.cpp PUBLIC decoder.hpp)
target_include_directories(wave_renderer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(wave_renderer PRIVATE cxx_std_23)
target_link_libraries(wave_renderer
  PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    FLAC
    FLAC++
    PkgConfig::FFTW
)  
set_target_properties(wave_renderer PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

nanobind_add_module(decoder python_bindings.cpp)
target_link_libraries(decoder PRIVATE wave_renderer)
set_target_properties(decoder PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)
