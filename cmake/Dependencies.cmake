# 重複して呼び出しても 1 回しか実行しない
include_guard(GLOBAL) 

find_package(Threads REQUIRED)

# 必要な submodule が取得出来ていないなら，取得方法を示して停止する関数
function(renderer_require_submodule directory required_file)
    if(NOT EXISTS "${PROJECT_SOURCE_DIR}/${directory}/${required_file}")
        message(FATAL_ERROR
            "Missing submodule: ${directory}."
            "Run 'git submodule update --init --recursive' in the repository root."
        )
    endif()
endfunction()

# -----------------------
# cuda-sampling
# -----------------------
# 乱数や点列を使うレンダラが有効なときだけ，外部ターゲットを登録する
function(renderer_require_cuda_sampling)
    if(NOT TARGET cuda_sampling::cuda_sampling)
        renderer_require_submodule(ext/cuda_sampling CMakeLists.txt)
        add_subdirectory("${renderer_SOURCE_DIR}/ext/cuda_sampling"
            "${renderer_BINARY_DIR}/cuda_sampling-build" EXCLUDE_FROM_ALL)
    endif()
endfunction()

# モデルをファイルから読みだすターゲットが呼ぶ
function(renderer_require_mesh_io)
    if(NOT TARGET renderer::mesh_io)
        add_subdirectory("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../libraries/mesh_io"
            "${renderer_BINARY_DIR}/libraries/mesh_io"
        )
    endif()
endfunction()

function(renderer_require_scene_io)
    if(NOT TARGET renderer::scene_io)
        renderer_require_mesh_io()
        add_subdirectory("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../libraries/scene_io"
            "${renderer_BINARY_DIR}/libraries/scene_io")
    endif()
endfunction()

# -----------------------
# OptiX SDK
# -----------------------

# OptiX のインストール場所を探す
set(OPTIX_ROOT "" CACHE PATH "OptiX SDK directory containing include/optix.h")
find_path(OPTIX_INCLUDE_DIR
    NAMES optix.h
    HINTS "${OPTIX_ROOT}" "$ENV{OPTIX_ROOT}" # CMake の変数と OS の環境変数のどちらも探索の候補とする
    PATH_SUFFIXES include
)

# OptiX が見つからない場合，中止
if(NOT OPTIX_INCLUDE_DIR)
    message(FATAL_ERROR "OptiX headers were not found. Configure with -DOPTIX_ROOT=<path to OptiX SDK>.")
endif()

# OptiX のバージョンを読み取る
# STRINGS: ファイルから文字列の行を取得
# REGEX: その正規表現に一致する行だけを取得
# #define OPTIX_VERSION (数字が一つ以上) の行を探す
file(STRINGS "${OPTIX_INCLUDE_DIR}/optix.h" _renderer_optix_version_line
    REGEX "^#define[ \t]+OPTIX_VERSION[ \t]+[0-9]+")

# 一致する行がない場合，中止
if(NOT _renderer_optix_version_line)
    message(FATAL_ERROR "Cannot read OPTIX_VERSION from ${OPTIX_INCLUDE_DIR}/optix.h")
endif()

# バージョン番号の抽出
# 数字の部分だけを抜き出す
string(REGEX REPLACE ".*OPTIX_VERSION[ \t]+([0-9]+).*" "\\1"
    _renderer_optix_version "${_renderer_optix_version_line}")

# 8.0 以前のバージョンは拒否して停止
if(_renderer_optix_version LESS 80000)
    message(FATAL_ERROR "This implementation requires OptiX 8.0 or later.")
endif()
message(STATUS "Renderer: OptiX header version=${_renderer_optix_version}")


# -----------------------
# cuda-driver-wrapper
# -----------------------
renderer_require_submodule(ext/cuda-driver-wrapper CMakeLists.txt)

# 通常はテストしない
set(CUDA_DRIVER_WRAPPER_BUILD_TESTS OFF CACHE BOOL
    "Build cuda-driver-wrapper tests" FORCE)

add_subdirectory(
    "${PROJECT_SOURCE_DIR}/ext/cuda-driver-wrapper" 
    "${CMAKE_CURRENT_BINARY_DIR}/cuda_driver_wrapper-build"
)

if(MSVC)
    target_compile_options(cuda_driver_wrapper PRIVATE /Zc:preprocessor)
endif()

# -----------------------
# cuda-render-math
# -----------------------
renderer_require_submodule(ext/cuda_render_math CMakeLists.txt)

# 通常はテストしない
set(CUDA_RENDER_MATH_BUILD_TESTS OFF CACHE BOOL
    "Build cuda_render_math tests" FORCE)

set(CUDA_RENDER_MATH_BUILD_CUDA_CHECK OFF CACHE BOOL
    "Build cuda_render_math CUDA header checks" FORCE)

add_subdirectory(
    "${PROJECT_SOURCE_DIR}/ext/cuda_render_math" 
    "${CMAKE_CURRENT_BINARY_DIR}/cuda_render_math-build"
)

# -----------------------
# MikkTSpace
# -----------------------
renderer_require_submodule(ext/MikkTSpace mikktspace.c)
add_library(renderer_mikktspace STATIC "${PROJECT_SOURCE_DIR}/ext/MikkTSpace/mikktspace.c")
add_library(MikkTSpace::MikkTSpace ALIAS renderer_mikktspace)
target_include_directories(renderer_mikktspace SYSTEM PUBLIC "${PROJECT_SOURCE_DIR}/ext/MikkTSpace")

# -----------------------
# fpng
# -----------------------
renderer_require_submodule(ext/fpng src/fpng.cpp)

set(_renderer_fpng_source "${PROJECT_SOURCE_DIR}/ext/fpng")

add_library(renderer_fpng STATIC
    "${_renderer_fpng_source}/src/fpng.cpp"
)

add_library(fpng::fpng ALIAS renderer_fpng)

target_include_directories(renderer_fpng SYSTEM PUBLIC
    "${_renderer_fpng_source}/src"
)
target_compile_features(renderer_fpng PRIVATE cxx_std_11)
set_target_properties(renderer_fpng PROPERTIES CXX_EXTENSIONS OFF)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(renderer_fpng PRIVATE -fno-strict-aliasing)

    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|i.86|x86)$")
        target_compile_options(renderer_fpng PRIVATE -msse4.1 -mpclmul)
    else()
        target_compile_options(renderer_fpng PRIVATE FPNG_NO_SSE=1)
    endif()
endif()

# -----------------------
# nlohmann/json
# -----------------------
renderer_require_submodule(ext/json CMakeLists.txt)

set(JSON_BuildTests OFF CACHE BOOL "Build nlohmann/json tests" FORCE)
set(JSON_Install OFF CACHE BOOL "Install nlohmann/json" FORCE)
set(JSON_MultipleHeaders OFF CACHE BOOL "Use nlohmann/json's single header" FORCE)

add_subdirectory(
    "${PROJECT_SOURCE_DIR}/ext/json" 
    "${CMAKE_CURRENT_BINARY_DIR}/json-build"
    EXCLUDE_FROM_ALL
)

