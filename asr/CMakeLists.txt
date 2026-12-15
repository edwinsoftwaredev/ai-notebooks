cmake_minimum_required(VERSION 4.4)
project(asr)

if (CMAKE_VERSION VERSION_LESS 3.18)
  set(DEV_MODULE Development)
else ()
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
  OUTPUT_VARIABLE nanobind_DIR
  COMMAND_ERROR_IS_FATAL ANY
)

add_subdirectory(../wave_renderer wave_renderer)

find_package(Arrow REQUIRED)
find_package(Parquet REQUIRED)
find_package(FLAC)
find_package(nanobind CONFIG REQUIRED)
find_package(CURL REQUIRED)
find_package(glaze CONFIG REQUIRED)
find_package(Threads REQUIRED)

add_library(asr)
target_sources(asr PRIVATE dataset_downloader.cpp dataset_processor.cpp datasets.hpp dataset_downloader.hpp)
target_compile_features(asr PRIVATE cxx_std_23)
target_link_libraries(asr
  PRIVATE
  Arrow::arrow_shared
  Parquet::parquet_shared
  FLAC
  FLAC++
  CURL::libcurl
  glaze::glaze
  wave_renderer
  Threads::Threads
)
set_target_properties(asr PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

add_executable(dataset_processor dataset_processor.cpp)
target_compile_features(dataset_processor PRIVATE cxx_std_23)
target_link_libraries(dataset_processor PRIVATE asr)

# nanobind_add_module(dataset_processor dataset_processor.cpp)
# target_link_libraries(dataset_processor PRIVATE asr)
# set_target_properties(dataset_processor PROPERTIES
#   LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
# )
