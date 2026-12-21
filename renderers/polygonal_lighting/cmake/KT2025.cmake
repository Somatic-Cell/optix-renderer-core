# KT, Shah & Narayanan (2025), Linearly Transformed Spherical Distributions
# for Interactive Single Scattering with Area Lights
option(RENDERER_ENABLE_KT2025 "Use the public VolumeLTC Henyey-Greenstein fit" OFF)
set(RENDERER_KT2025_LUT "" CACHE FILEPATH "Offline copy of VolumeLTC OptixRenderer/precomputation/hg_ltu.cuh")
target_sources(renderer_polygonal_lighting_types PRIVATE src/kt_lut.cpp)
if(NOT RENDERER_ENABLE_KT2025)
    return()
endif()

set(_kt_dir "${CMAKE_CURRENT_BINARY_DIR}/kt2025")
set(_kt_sha256 "a0cab0fa8c93dd0c2382b14cb90c7ffc3fde897692ea1e1e51f90779fe1dfcb1")
file(MAKE_DIRECTORY "${_kt_dir}")
if(RENDERER_KT2025_LUT)
    set(_kt_file "${RENDERER_KT2025_LUT}")
    file(SHA256 "${_kt_file}" _kt_actual)
    if(NOT _kt_actual STREQUAL _kt_sha256)
        message(FATAL_ERROR "Unexpected KT 2025 LUT SHA256 for ${_kt_file}. Use the pinned hg_ltu.cuh with original line endings.")
    endif()
else()
    set(_kt_commit "0b0b3fae79d7cc79b4d28af28622dbc64bd02a10")
    set(_kt_file "${_kt_dir}/hg_ltu.cuh")
    file(DOWNLOAD
        "https://raw.githubusercontent.com/AakashKT/VolumeLTC/${_kt_commit}/OptixRenderer/precomputation/hg_ltu.cuh"
        "${_kt_file}" EXPECTED_HASH "SHA256=${_kt_sha256}" TLS_VERIFY ON TIMEOUT 60)
endif()

# 検証済みの表だけを使用する．元ファイルは変更せず，生成時に MSVC の縮小変換警告を避ける．
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_kt_file}")
file(READ "${_kt_file}" _kt_data)
string(REGEX REPLACE "([0-9]+[.][0-9]+)([,}])" "\\1f\\2" _kt_data "${_kt_data}")
string(REPLACE "float lt" "constexpr float lt" _kt_data "${_kt_data}")
file(CONFIGURE OUTPUT "${_kt_dir}/kt2025_hg_ltu.inc" CONTENT "${_kt_data}" @ONLY)
target_include_directories(renderer_polygonal_lighting_types PRIVATE "${_kt_dir}")
target_compile_definitions(renderer_polygonal_lighting_types PRIVATE RENDERER_ENABLE_KT2025=1)