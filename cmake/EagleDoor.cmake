# SPDX-License-Identifier: Apache-2.0
#
# libeagle_door.so: eagle's C door (eagle/door), exported as eagle::door.
#
#   EAGLE_BUILD_DOOR=ON                      build and install it
#   EAGLE_DOOR_FACTS=<facts header>          the facts header of the build (aether's linalg needs it first); required, no default
#   EAGLE_DOOR_CUDA_FACTS=<facts header>     the facts header of the device loop; required when eagle is in CUDA mode
#   EAGLE_DOOR_ROWS=<eagle_door_rows.h>      the row tables (weights, gemm routes), force-included into Context.cpp only;
#                                            default: the door's own test rows, test/rows/host_device/ for a CUDA door,
#                                            test/rows/host/ for a host-only door
#
# The sources and their compile flags are in sources.txt, by group. A library is built from the groups core and host and either
# device (CUDA mode: the device group is built in, device/Loop.cu, linked to the CUDA runtime) or absent (C++ mode: the device seam
# refuses at run time). The library exports eg_* names only (door.map).

set(EAGLE_DOOR_FACTS "" CACHE FILEPATH "The facts header, included first by the door's sources")
set(EAGLE_DOOR_CUDA_FACTS "" CACHE FILEPATH "The facts header, included first by the door's device loop (CUDA mode)")

set(_door "${CMAKE_CURRENT_SOURCE_DIR}/eagle/door")
if(EAGLE_CPP_MODE)
  set(_default_rows "${_door}/test/rows/host/eagle_door_rows.h")
else()
  set(_default_rows "${_door}/test/rows/host_device/eagle_door_rows.h")
endif()
set(EAGLE_DOOR_ROWS "${_default_rows}" CACHE FILEPATH "The row header (EG_WEIGHT_ROWS, EG_GEMM_ROUTE_ROWS), included into Context.cpp")

if(NOT EAGLE_DOOR_ROWS OR NOT EXISTS "${EAGLE_DOOR_ROWS}")
  message(FATAL_ERROR "EAGLE_BUILD_DOOR: EAGLE_DOOR_ROWS names no file (default: the door's test/rows/)")
endif()
if(NOT EAGLE_DOOR_FACTS OR NOT EXISTS "${EAGLE_DOOR_FACTS}")
  message(FATAL_ERROR "EAGLE_BUILD_DOOR: set EAGLE_DOOR_FACTS to the facts header of the build")
endif()
if(NOT EAGLE_CPP_MODE AND (NOT EAGLE_DOOR_CUDA_FACTS OR NOT EXISTS "${EAGLE_DOOR_CUDA_FACTS}"))
  message(FATAL_ERROR "EAGLE_BUILD_DOOR in CUDA mode: set EAGLE_DOOR_CUDA_FACTS to the facts header of the device loop")
endif()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_door}/sources.txt")
file(STRINGS "${_door}/sources.txt" _door_lines REGEX "^[^#]")
if(EAGLE_CPP_MODE)
  set(_groups core host absent)
else()
  set(_groups core host device)
endif()
set(_door_src "")
set(_door_cuda_src "")
foreach(_line IN LISTS _door_lines)
  if(_line MATCHES "^flags ([a-z]+) (.+)$")
    separate_arguments(_flags_${CMAKE_MATCH_1} UNIX_COMMAND "${CMAKE_MATCH_2}")
  elseif(_line MATCHES "^([a-z]+) (.+)$")
    set(_group "${CMAKE_MATCH_1}")
    if(_group IN_LIST _groups)
      list(APPEND _files_${_group} "${_door}/${CMAKE_MATCH_2}")
    endif()
  endif()
endforeach()
foreach(_group IN LISTS _groups)
  foreach(_file IN LISTS _files_${_group})
    if(_file MATCHES "\\.cu$")
      list(APPEND _door_cuda_src "${_file}")
    else()
      list(APPEND _door_src "${_file}")
      set_source_files_properties("${_file}" PROPERTIES COMPILE_OPTIONS "${_flags_${_group}}")
    endif()
  endforeach()
endforeach()

find_package(Threads REQUIRED)
add_library(eagle_door SHARED ${_door_src})
add_library(eagle::door ALIAS eagle_door)
set_target_properties(eagle_door PROPERTIES OUTPUT_NAME eagle_door EXPORT_NAME door)
set_property(SOURCE "${_door}/Context.cpp" APPEND PROPERTY COMPILE_OPTIONS "-include;${EAGLE_DOOR_ROWS}")
set_source_files_properties("${_door}/Context.cpp" PROPERTIES OBJECT_DEPENDS "${EAGLE_DOOR_ROWS}")
# aether contributes its headers only: its package's mode defines are not the door's.
target_include_directories(eagle_door
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" $<TARGET_PROPERTY:aether::aether,INTERFACE_INCLUDE_DIRECTORIES>
  INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_options(eagle_door PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-include;${EAGLE_DOOR_FACTS}>")
# door.map is the one list of exported names; Apple's ld takes it as an exported-symbols list (the global pattern with the C symbol
# underscore) and refuses undefined symbols by default-error, GNU ld by --version-script and --no-undefined.
if(APPLE)
  file(READ "${_door}/door.map" _door_map)
  string(REGEX MATCH "global: *([^;]*);" _unused "${_door_map}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/door.exp" "_${CMAKE_MATCH_1}\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_door}/door.map")
  target_link_options(eagle_door PRIVATE
    -Wl,-exported_symbols_list,${CMAKE_CURRENT_BINARY_DIR}/door.exp -Wl,-undefined,error)
else()
  target_link_options(eagle_door PRIVATE
    -Wl,--version-script=${_door}/door.map -Wl,--no-undefined)
endif()
target_link_libraries(eagle_door PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
set_property(TARGET eagle_door APPEND PROPERTY LINK_DEPENDS "${_door}/door.map")

# CUDA mode: the device group's loop is the one CUDA unit.
if(NOT EAGLE_CPP_MODE)
  find_package(CUDAToolkit REQUIRED)
  target_sources(eagle_door PRIVATE ${_door_cuda_src})
  # static runtime: the device group needs only the driver at run time
  target_link_libraries(eagle_door PRIVATE CUDA::cudart_static)
  set_source_files_properties(${_door_cuda_src} PROPERTIES
    COMPILE_OPTIONS "-Wno-deprecated-gpu-targets;-Werror=all-warnings;-diag-suppress=20050;-include;${EAGLE_DOOR_CUDA_FACTS};-Xcompiler=-fPIC,-fvisibility=hidden,-Wall,-Wextra"
    COMPILE_DEFINITIONS AETHER_HAS_CUDA)
  # The loop is the one CUDA unit: C++20 as the old path's device recipe.
  set_target_properties(eagle_door PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
endif()

install(TARGETS eagle_door EXPORT ${PROJECT_NAME}_Targets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
# The door's public C headers, with the library; its private headers and sources are not installed.
install(FILES "${_door}/eg_door.h" "${_door}/eg_unit_meta.h" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/eagle/door")
