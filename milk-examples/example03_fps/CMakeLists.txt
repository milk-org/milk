cmake_minimum_required(VERSION 3.16)
project(example03_fps C)

# Out-of-tree build against an installed milk (default prefix /usr/local/milk)
find_package(ImageStreamIO REQUIRED PATHS /usr/local/milk/lib/cmake)
find_package(milk REQUIRED PATHS /usr/local/milk/lib/cmake)

# Headers from the milk source tree: the installed include/ does not resolve the paths its own
# headers use (e.g. "libprocessinfo/processtools.h"); milk_config.h comes from the install.
get_filename_component(MILK_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../src ABSOLUTE)
set(MILK_INC
    ${MILK_SRC}
    ${MILK_SRC}/engine
    ${MILK_SRC}/engine/libfps
    ${MILK_SRC}/engine/libcomputeunit
    ${MILK_SRC}/engine/libprocessinfo
    ${MILK_SRC}/engine/libmilkdata
    ${MILK_SRC}/engine/libmilkcommon
    ${MILK_SRC}/cli/CLIcore
    ${MILK_SRC}/cli/CLIcore/CLIcore
    ${MILK_SRC}/cli/libmilkscript
    ${milk_INCLUDE_DIR})
# milk::milkCOREMODmemory names milkCOREMODiofits without its namespace
link_directories(${milk_LIBRARY_DIR})
set(MILK_LIBS milk::milkCOREMODmemory milk::milkcomputeunit milk::milkfps milk::milkprocessinfo
              milk::milkdata ImageStreamIO::ImageStreamIO m)

# Module: both runnables, compiled once with MILK_NO_CLI; loaded by the CLI and linked by the
# fpsexecs
add_library(example03fps SHARED example03fps_module.c processor.c writer.c)
set_target_properties(example03fps PROPERTIES PREFIX "")
target_compile_definitions(example03fps PRIVATE MILK_NO_CLI)
target_include_directories(example03fps PUBLIC ${MILK_INC})
target_link_libraries(example03fps PUBLIC ${MILK_LIBS})

# One fpsexec per runnable: milk-fpsexec-<id> of its EXPORT_FPSEXEC line
foreach(_exe IN ITEMS "example03-processor:runnable_example03_processor03"
                      "example03-writer:runnable_example03_writer03")
  string(REPLACE ":" ";" _exe "${_exe}")
  list(GET _exe 0 _id)
  list(GET _exe 1 _unit)
  add_executable(milk-fpsexec-${_id} fpsexec_main.c)
  target_compile_definitions(milk-fpsexec-${_id} PRIVATE UNIT=${_unit})
  # As milk's own fpsexecs (cmake/milk_standalone.cmake): the installed COREMOD libraries
  # reference CLI symbols that an fpsexec never calls
  target_link_libraries(milk-fpsexec-${_id} PRIVATE example03fps -Wl,--allow-shlib-undefined)
  set_target_properties(milk-fpsexec-${_id} PROPERTIES BUILD_RPATH "$ORIGIN")
endforeach()
