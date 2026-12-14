cmake_minimum_required(VERSION 3.23)

project(CyNGS
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Gaussian Splatting - Real-time Relightable PBR Scaffold-GS library built on CyNNL 0.4 (C++20 + Slang + Vulkan 1.3)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNGS_ENABLE_VULKAN       "Build Vulkan 1.3 + Slang runtime (cyngs_vk)"          ON)
option(CYNGS_BUILD_BAKER_CLI     "Build cyngs-bake CLI tool"                            ${PROJECT_IS_TOP_LEVEL})
option(CYNGS_BUILD_TESTS         "Build CPU and Vulkan unit/parity tests"               ${PROJECT_IS_TOP_LEVEL})
option(CYNGS_BUILD_BENCHMARKS    "Build Vulkan benchmarks (requires Vulkan)"            ${PROJECT_IS_TOP_LEVEL})
option(CYNGS_ENABLE_SANITIZERS   "Enable AddressSanitizer (+ UBSan on GCC/Clang)"       OFF)
option(CYNGS_WARNINGS_AS_ERRORS  "Treat compiler warnings as errors on CyNGS targets"   OFF)

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

if(CYNGS_ENABLE_SANITIZERS)
    if(MSVC)
        foreach(_cfg_var CMAKE_C_FLAGS_DEBUG CMAKE_CXX_FLAGS_DEBUG)
            string(REGEX REPLACE "/RTC[1csu]*" "" ${_cfg_var} "${${_cfg_var}}")
        endforeach()
        add_compile_options(/fsanitize=address /Zi)
        add_link_options(/INCREMENTAL:NO /DEBUG)
    else()
        add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    endif()
endif()

# Include by full path so CyNNL's own CMAKE_MODULE_PATH is never shadowed.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImportCyNNL.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Deps.cmake")

# ---------------------------------------------------------------------------
# Target configuration helper (PRIVATE flags only)
# ---------------------------------------------------------------------------
function(cyngs_configure_target target_name)
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNGS_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNGS_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Target: cyngs_core (ALIAS cyngs::core, 100% C++20, zero Vulkan)
# ---------------------------------------------------------------------------
add_library(cyngs_core STATIC
    src/core/config.cpp
    src/core/asset.cpp
    src/core/serializer.cpp
    src/core/ewa.cpp
    src/core/rasterizer.cpp
    src/core/ray.cpp
    src/core/mesh.cpp
    src/core/cpu_session.cpp
    src/core/ppm.cpp
)
add_library(cyngs::core ALIAS cyngs_core)

target_include_directories(cyngs_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cyngs_core
    PUBLIC
        cynnl::core
)
cyngs_configure_target(cyngs_core)

# ---------------------------------------------------------------------------
# Target: cyngs_vk (ALIAS cyngs::vk, optional when CYNGS_ENABLE_VULKAN=ON)
# ---------------------------------------------------------------------------
set(CYNGS_HAS_VK FALSE)
if(CYNGS_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
    set(CYNGS_HAS_VK TRUE)
endif()

# ---------------------------------------------------------------------------
# Target: cyngs_bake (ALIAS cyngs::bake, CPU + optional GPU baker)
# ---------------------------------------------------------------------------
add_library(cyngs_bake STATIC src/bake/baker_cpu.cpp)
add_library(cyngs::bake ALIAS cyngs_bake)

target_include_directories(cyngs_bake
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cyngs_bake
    PUBLIC
        cyngs::core
)
if(CYNGS_HAS_VK)
    # Keep both bakers in one archive. The GPU baker calls the CPU mesh
    # initialization and quality routines, while bakeMesh dispatches to either.
    target_sources(cyngs_bake PRIVATE src/vk/baker_vk.cpp)
    target_link_libraries(cyngs_bake PUBLIC cyngs::vk)
    target_compile_definitions(cyngs_bake PUBLIC CYNGS_HAS_VULKAN=1)
    if(TARGET cynnl::vk_headless)
        target_link_libraries(cyngs_bake PRIVATE cynnl::vk_headless)
        target_compile_definitions(cyngs_bake PRIVATE CYNGS_HAS_VK_HEADLESS=1)
    endif()
else()
    target_compile_definitions(cyngs_bake PUBLIC CYNGS_HAS_VULKAN=0)
endif()
cyngs_configure_target(cyngs_bake)

# ---------------------------------------------------------------------------
# CLI: cyngs-bake
# ---------------------------------------------------------------------------
if(CYNGS_BUILD_BAKER_CLI AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bake/cli_main.cpp")
    add_executable(cyngs-bake src/bake/cli_main.cpp)
    target_link_libraries(cyngs-bake PRIVATE cyngs::bake)
    if(CYNGS_HAS_VK AND TARGET cynnl::vk_headless)
        target_link_libraries(cyngs-bake PRIVATE cynnl::vk_headless)
        target_compile_definitions(cyngs-bake PRIVATE CYNGS_HAS_VK_HEADLESS=1)
    endif()
    cyngs_configure_target(cyngs-bake)
endif()

# ---------------------------------------------------------------------------
# Tests & Benchmarks
# ---------------------------------------------------------------------------
set(CYNGS_HAS_VK_HEADLESS FALSE)
if(TARGET cynnl::vk_headless)
    set(CYNGS_HAS_VK_HEADLESS TRUE)
endif()

if(CYNGS_BUILD_TESTS)
    enable_testing()

    add_executable(cyngs-tests-cpu
        tests/test_cpu.cpp
    )
    target_link_libraries(cyngs-tests-cpu PRIVATE cyngs::bake doctest::doctest)
    cyngs_configure_target(cyngs-tests-cpu)
    add_test(NAME cyngs-tests-cpu COMMAND cyngs-tests-cpu)

    if(CYNGS_HAS_VK AND CYNGS_HAS_VK_HEADLESS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vulkan.cpp")
        add_executable(cyngs-tests-vulkan
            tests/test_vulkan.cpp
        )
        target_link_libraries(cyngs-tests-vulkan PRIVATE cyngs::bake cyngs::vk cynnl::vk_headless doctest::doctest)
        target_compile_definitions(cyngs-tests-vulkan PRIVATE
            CYNGS_SPIRV_DIR="${CYNGS_SPIRV_OUTPUT_DIR}"
        )
        cyngs_configure_target(cyngs-tests-vulkan)
        add_test(NAME cyngs-tests-vulkan COMMAND cyngs-tests-vulkan)
    endif()
endif()

if(CYNGS_BUILD_BENCHMARKS AND CYNGS_HAS_VK AND CYNGS_HAS_VK_HEADLESS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/bench_main.cpp")
    add_executable(cyngs-bench
        bench/bench_main.cpp
    )
    target_link_libraries(cyngs-bench PRIVATE cyngs::bake cyngs::vk cynnl::vk_headless)
    cyngs_configure_target(cyngs-bench)
endif()
