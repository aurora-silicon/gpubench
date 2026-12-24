# SPDX-License-Identifier: GPL-2.0-only
# Shared libraries for every gpubench Vulkan executor.
add_library(gb_common STATIC src/gb_common.c)
target_include_directories(gb_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(gb_common PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
target_link_libraries(gb_common PUBLIC m pthread)

add_library(gb_vk STATIC src/gb_vk.c)
target_include_directories(gb_vk PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${GB_VK_INC})
target_compile_options(gb_vk PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
target_link_libraries(gb_vk PUBLIC gb_common ${GB_VULKAN_LIB})

# SPIR-V for the suite's shaders, embedded into the executor.
set(GB_SHADER_DIR ${CMAKE_SOURCE_DIR}/suite/shaders)
set(GB_SHADERS
  light.comp alu.comp bw.comp fs.vert color.frag texture.frag material.frag geom.vert tvb.vert
  uber_div.comp uber_uni.comp uber_ilp.comp uber_sram.comp
  conv2d_h.comp conv2d_v.comp stereo.comp
  edge_sobel.comp edge_nms.comp edge_harris_resp.comp edge_harris_nms.comp
  deferred_geom.vert deferred_geom.frag
  deferred_tile.frag deferred_tile_msaa.frag
  deferred_dram.frag deferred_dram_msaa.frag
  mdi.vert mdi.frag
  pso_comp.comp pso_uber.comp pso_gfx.vert pso_gfx.frag
  compress_mrt4.frag compress_write1.frag compress_sample4.frag
  compress_sample1.frag compress_array.frag compress_store.comp
  shadow_depth.vert shadow_depth_inv.vert shadow_alpha.frag shadow_pcf.frag
  cull_mdi.comp cull_mdi.vert cull_mdi.frag
  bubo.vert bubo.frag
  fp16_gemv.comp fp16_alumix.comp
  postfx_scene.vert postfx_scene.frag postfx_down.frag postfx_up.frag postfx_tonemap.frag
  blur_fp32_h.comp blur_fp32_v.comp corner_ring.comp desc_search.comp chain_step.comp msaa_merge.frag
  pass_chain.frag
  deferred_light.comp
  tile_reduce8.comp tile_reduce16.comp tile_reduce32.comp
  small_dispatch_p0.comp small_dispatch_p32.comp small_dispatch_p128.comp
  dx11_draw.vert dx11_draw.frag tiny_pass.frag
  pass_split.vert pass_split.frag pass_split_gap.comp
  cp_fog.comp cp_light_classify.comp cp_light.comp
  cp_gbuf.vert cp_gbuf.frag cp_depth.vert
  cp_disjoint_uab.frag cp_disjoint_cdm.comp cp_disjoint_cdm.frag
  cp_desc_churn.comp)
set(spv_files)
foreach(s IN LISTS GB_SHADERS)
  set(out ${CMAKE_CURRENT_BINARY_DIR}/spv/${s}.spv)
  set(env vulkan1.3)
  set(deps ${GB_SHADER_DIR}/${s})
  if(s MATCHES "^tile_reduce")
    # SPIR-V 1.3: from SPIR-V 1.6 on the subgroup size of a compute shader may vary by default, which
    # keeps a driver from relying on full subgroups for the tile (suite/README.md, compute.tile_reduce).
    set(env vulkan1.1)
    list(APPEND deps ${GB_SHADER_DIR}/tile_reduce.glsl)
  endif()
  if(s STREQUAL "material.frag")
    list(APPEND deps ${GB_SHADER_DIR}/material_body.glsl)
  endif()
  if(s MATCHES "^small_dispatch")
    list(APPEND deps ${GB_SHADER_DIR}/small_dispatch.glsl)
  endif()
  add_custom_command(OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/spv
    COMMAND ${GLSLANG} -V --target-env ${env} -o ${out} ${GB_SHADER_DIR}/${s}
    DEPENDS ${deps} VERBATIM)
  list(APPEND spv_files ${out})
endforeach()
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/shaders.c
  COMMAND ${CMAKE_COMMAND} "-DSPV_FILES=${spv_files}" -DOUT=${CMAKE_CURRENT_BINARY_DIR}/shaders.c
          -P ${GB_SHADER_DIR}/embed.cmake
  DEPENDS ${spv_files} ${GB_SHADER_DIR}/embed.cmake VERBATIM)

add_executable(gpubench-vk src/main.c src/tests.c src/tests_wave1.c src/tests_wave2.c src/tests_wave3.c src/tests_rebind.c src/tests_gtav.c src/tests_cp2077.c src/gb_wave1_ref.c src/gb_wave2_ref.c src/gb_wave3_ref.c src/gb_games_ref.c src/tests_aaa_native.c src/tests_aaa.c src/tests_material.c ${CMAKE_CURRENT_BINARY_DIR}/shaders.c)
target_include_directories(gpubench-vk PRIVATE src)
target_compile_options(gpubench-vk PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
target_compile_definitions(gpubench-vk PRIVATE GB_SUITE_SHA="${GB_SUITE_SHA}")
target_link_libraries(gpubench-vk PRIVATE gb_vk)
