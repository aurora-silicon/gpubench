# SPDX-License-Identifier: GPL-2.0-only
# Threadgroup-memory occupancy probe (Vulkan).
set(out ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/tgmocc.spv)
add_custom_command(OUTPUT ${out}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
  COMMAND ${GLSLANG} -V --target-env vulkan1.2 -o ${out} ${CMAKE_CURRENT_SOURCE_DIR}/tgmocc.comp
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tgmocc.comp VERBATIM)
add_custom_target(tgmocc_spv ALL DEPENDS ${out})
add_executable(gpubench-tgmocc tgmocc.c)
add_dependencies(gpubench-tgmocc tgmocc_spv)
target_include_directories(gpubench-tgmocc PRIVATE ${GB_VK_INC})
target_compile_options(gpubench-tgmocc PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
target_link_libraries(gpubench-tgmocc PRIVATE ${GB_VULKAN_LIB})
