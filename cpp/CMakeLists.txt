cmake_minimum_required(VERSION 3.20)
if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)  # LIBXC_ROOT is a search root of find_package (searched first below anyway)
endif()
project(jsiesta_ffi LANGUAGES CXX)

# Two ways in: `make ffi` (cpp/build of the source tree, the development set-up) and `pip install .`
# (scikit-build-core, which defines SKBUILD and installs the library into jax_siesta/_lib of the wheel).

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Release unless a build type is given (scikit-build-core passes Release itself). The optimisation flags are the
# explicit -O3 -Wall -Wextra below; Release adds CMake's -O3 -DNDEBUG (the sources use no assert()).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug, Release, RelWithDebInfo, MinSizeRel)" FORCE)
endif()

# Options. The environment variables of the same name give the defaults, so that `pip install .` and `make ffi`
# can be steered without CMake arguments (JSIESTA_USE_LIBXC=OFF pip install .).
set(_jsiesta_use_libxc_default ON)
if(DEFINED ENV{JSIESTA_USE_LIBXC} AND NOT "$ENV{JSIESTA_USE_LIBXC}" STREQUAL "")
    set(_jsiesta_use_libxc_default "$ENV{JSIESTA_USE_LIBXC}")
endif()
set(_jsiesta_enable_cuda_default OFF)
if(DEFINED ENV{JSIESTA_ENABLE_CUDA} AND NOT "$ENV{JSIESTA_ENABLE_CUDA}" STREQUAL "")
    set(_jsiesta_enable_cuda_default "$ENV{JSIESTA_ENABLE_CUDA}")
endif()
option(JSIESTA_USE_LIBXC
    "Link Libxc (meta-GGA and hybrid functionals need it). ON: configuring fails when Libxc is not found."
    ${_jsiesta_use_libxc_default})
option(JSIESTA_ENABLE_CUDA "Build CUDA FFI kernels" ${_jsiesta_enable_cuda_default})
set(JSIESTA_INSTALL_DIR "jax_siesta/_lib" CACHE STRING
    "Install destination of the library, relative to the install prefix (the wheel's platlib for pip)")

# --- XLA FFI header, shipped with jaxlib -------------------------------------------------------------------------
# The interpreter of the build comes first: with pip that is the isolated build environment, which gets jaxlib from
# [build-system] requires in pyproject.toml.
set(JSIESTA_JAXLIB_VERSION "unknown")
if(NOT XLA_FFI_INCLUDE_DIR)
    foreach(_py_cand
        "${Python_EXECUTABLE}"
        "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/bin/python"
        "$ENV{VIRTUAL_ENV}/bin/python"
        "python3"
    )
        if(_py_cand AND NOT XLA_FFI_INCLUDE_DIR)
            execute_process(
                COMMAND "${_py_cand}" -c
                    "import jaxlib, jaxlib.version, pathlib; print(pathlib.Path(jaxlib.__file__).parent / 'include'); print(jaxlib.version.__version__)"
                OUTPUT_VARIABLE _probe_out
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
            string(REPLACE "\n" ";" _probe_list "${_probe_out}")
            list(LENGTH _probe_list _probe_len)
            if(_probe_len EQUAL 2)
                list(GET _probe_list 0 _probe_inc)
                list(GET _probe_list 1 _probe_ver)
                if(EXISTS "${_probe_inc}/xla/ffi/api/ffi.h")
                    set(XLA_FFI_INCLUDE_DIR "${_probe_inc}")
                    set(JSIESTA_JAXLIB_VERSION "${_probe_ver}")
                    message(STATUS "XLA FFI header from jaxlib ${_probe_ver} (${_py_cand}): ${_probe_inc}")
                endif()
            endif()
        endif()
    endforeach()
endif()

if(NOT EXISTS "${XLA_FFI_INCLUDE_DIR}/xla/ffi/api/ffi.h")
    message(FATAL_ERROR
        "Could not locate xla/ffi/api/ffi.h (XLA_FFI_INCLUDE_DIR='${XLA_FFI_INCLUDE_DIR}'). It ships with jaxlib: "
        "run CMake from an environment where `python -c 'import jaxlib'` works (set VIRTUAL_ENV, or "
        "-DPython3_EXECUTABLE=/path/to/python), or pass -DXLA_FFI_INCLUDE_DIR=<site-packages>/jaxlib/include.")
endif()

add_library(jsiesta_ffi SHARED
    src/ffi_registry.cpp
    src/two_center.cpp
    src/grid_ffi.cpp
    src/xc_ffi.cpp
    src/kb_three_center.cpp
    src/eri.cpp
    src/hfx.cpp
    src/lri.cpp
    src/planewave.cpp
)

target_include_directories(jsiesta_ffi
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_include_directories(jsiesta_ffi SYSTEM
    PUBLIC
        "${XLA_FFI_INCLUDE_DIR}"
)

find_package(Threads REQUIRED)
target_compile_options(jsiesta_ffi PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)
target_link_libraries(jsiesta_ffi PRIVATE Threads::Threads)

# --- Libxc --------------------------------------------------------------------------------------------------------
# Search order: LIBXC_ROOT (CMake variable or environment; only there when given), then a CMake package
# (CMAKE_PREFIX_PATH, system prefixes), then pkg-config (`pkg-config libxc`, PKG_CONFIG_PATH), then the standard
# library directories, /opt/etsf last. Releases 5.1 to 7.x work.
set(JSIESTA_LIBXC_VERSION "")
set(JSIESTA_LIBXC_LOCATION "")
if(JSIESTA_USE_LIBXC)
    set(_libxc_root "${LIBXC_ROOT}")
    if(NOT _libxc_root AND DEFINED ENV{LIBXC_ROOT})
        set(_libxc_root "$ENV{LIBXC_ROOT}")
    endif()
    set(_libxc_how "")
    if(_libxc_root)
        find_package(Libxc CONFIG QUIET PATHS "${_libxc_root}" NO_DEFAULT_PATH)
        if(Libxc_FOUND)
            set(_libxc_how "config")
        else()
            find_path(LIBXC_INCLUDE_DIR NAMES xc.h PATHS "${_libxc_root}/include" NO_DEFAULT_PATH)
            find_library(LIBXC_LIBRARY NAMES xc PATHS "${_libxc_root}/lib" "${_libxc_root}/lib64" NO_DEFAULT_PATH)
            if(LIBXC_INCLUDE_DIR AND LIBXC_LIBRARY)
                set(_libxc_how "path")
            else()
                message(FATAL_ERROR
                    "LIBXC_ROOT=${_libxc_root} does not contain Libxc (include/xc.h and lib/libxc.so, or "
                    "lib/cmake/Libxc). Correct LIBXC_ROOT, or unset it to search CMAKE_PREFIX_PATH, pkg-config and "
                    "the system directories.")
            endif()
        endif()
    else()
        find_package(Libxc CONFIG QUIET)
        if(Libxc_FOUND)
            set(_libxc_how "config")
        else()
            find_package(PkgConfig QUIET)
            if(PKG_CONFIG_FOUND)
                pkg_check_modules(LIBXC_PC QUIET IMPORTED_TARGET libxc)
            endif()
            if(LIBXC_PC_FOUND)
                set(_libxc_how "pkgconfig")
            else()
                find_path(LIBXC_INCLUDE_DIR NAMES xc.h PATHS /opt/etsf/include)
                find_library(LIBXC_LIBRARY NAMES xc PATHS /opt/etsf/lib)
                if(LIBXC_INCLUDE_DIR AND LIBXC_LIBRARY)
                    set(_libxc_how "path")
                endif()
            endif()
        endif()
    endif()

    if(_libxc_how STREQUAL "config")
        target_link_libraries(jsiesta_ffi PRIVATE Libxc::xc)
        set(JSIESTA_LIBXC_VERSION "${Libxc_VERSION}")
        set(JSIESTA_LIBXC_LOCATION "${Libxc_DIR}")
    elseif(_libxc_how STREQUAL "pkgconfig")
        target_link_libraries(jsiesta_ffi PRIVATE PkgConfig::LIBXC_PC)
        set(JSIESTA_LIBXC_VERSION "${LIBXC_PC_VERSION}")
        set(JSIESTA_LIBXC_LOCATION "pkg-config: ${LIBXC_PC_LIBDIR}")
    elseif(_libxc_how STREQUAL "path")
        target_include_directories(jsiesta_ffi SYSTEM PRIVATE "${LIBXC_INCLUDE_DIR}")
        target_link_libraries(jsiesta_ffi PRIVATE "${LIBXC_LIBRARY}")
        if(EXISTS "${LIBXC_INCLUDE_DIR}/xc_version.h")
            file(STRINGS "${LIBXC_INCLUDE_DIR}/xc_version.h" _xc_ver_line REGEX "#define XC_VERSION \"")
            string(REGEX REPLACE ".*XC_VERSION \"([^\"]*)\".*" "\\1" JSIESTA_LIBXC_VERSION "${_xc_ver_line}")
        endif()
        set(JSIESTA_LIBXC_LOCATION "${LIBXC_LIBRARY}")
    else()
        message(FATAL_ERROR
            "Libxc was not found, and JSIESTA_USE_LIBXC is ON (the default).\n"
            "Without Libxc the meta-GGA (SCAN, R2SCAN, TPSS) and hybrid (HSE06, PBE0, B3LYP) functionals are not "
            "available: every input that asks for one is refused. Point the build to Libxc 5.1 to 7.x with one of\n"
            "  LIBXC_ROOT=/path/to/libxc            (the prefix with include/xc.h and lib/libxc.so)\n"
            "  CMAKE_PREFIX_PATH=/path/to/libxc     (a prefix with lib/cmake/Libxc)\n"
            "  PKG_CONFIG_PATH=/path/to/libxc/lib/pkgconfig\n"
            "or install it system-wide (Debian/Ubuntu: apt install libxc-dev). To build without Libxc (built-in LDA "
            "and GGA only), opt out explicitly: JSIESTA_USE_LIBXC=OFF in the environment (pip install, make ffi), "
            "pip install -C cmake.define.JSIESTA_USE_LIBXC=OFF, or cmake -DJSIESTA_USE_LIBXC=OFF.")
    endif()
    target_compile_definitions(jsiesta_ffi PRIVATE JSIESTA_HAS_LIBXC=1)
    message(STATUS "Linked Libxc ${JSIESTA_LIBXC_VERSION} (${_libxc_how}: ${JSIESTA_LIBXC_LOCATION})")
else()
    message(STATUS "JSIESTA_USE_LIBXC=OFF: built without Libxc (built-in LDA and GGA functionals only; meta-GGAs "
        "and hybrids are not available)")
endif()

if(JSIESTA_ENABLE_CUDA)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "80")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_sources(jsiesta_ffi PRIVATE cuda/rhoofd_vmat.cu)
    target_compile_definitions(jsiesta_ffi PRIVATE JSIESTA_HAS_CUDA=1)
    target_link_libraries(jsiesta_ffi PRIVATE CUDA::cudart)
    set_target_properties(jsiesta_ffi PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    )
endif()

# The installed library keeps the directories of the shared libraries it was linked against (Libxc, CUDA) in its
# RPATH, so it loads without LD_LIBRARY_PATH. A library built this way is tied to those paths on this machine.
set_target_properties(jsiesta_ffi PROPERTIES
    OUTPUT_NAME "jsiesta_ffi"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    INSTALL_RPATH_USE_LINK_PATH TRUE
)

# Build record read by jax_siesta.app.provenance (jsiesta --info and the provenance of every run).
set(JSIESTA_BUILD_INFO "${CMAKE_CURRENT_BINARY_DIR}/jsiesta_ffi_build.json")
if(JSIESTA_USE_LIBXC)
    set(_bi_libxc "true")
else()
    set(_bi_libxc "false")
endif()
if(JSIESTA_ENABLE_CUDA)
    set(_bi_cuda "true")
else()
    set(_bi_cuda "false")
endif()
if(SKBUILD)
    set(_bi_route "pip (scikit-build-core ${SKBUILD_CORE_VERSION})")
else()
    set(_bi_route "cmake")
endif()
file(WRITE "${JSIESTA_BUILD_INFO}" "{
  \"build_route\": \"${_bi_route}\",
  \"build_type\": \"${CMAKE_BUILD_TYPE}\",
  \"compiler\": \"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\",
  \"cmake_version\": \"${CMAKE_VERSION}\",
  \"jaxlib_headers\": \"${JSIESTA_JAXLIB_VERSION}\",
  \"libxc\": ${_bi_libxc},
  \"libxc_version\": \"${JSIESTA_LIBXC_VERSION}\",
  \"libxc_location\": \"${JSIESTA_LIBXC_LOCATION}\",
  \"cuda\": ${_bi_cuda}
}
")

install(TARGETS jsiesta_ffi
    LIBRARY DESTINATION "${JSIESTA_INSTALL_DIR}"
    RUNTIME DESTINATION "${JSIESTA_INSTALL_DIR}"
)
install(FILES "${JSIESTA_BUILD_INFO}" DESTINATION "${JSIESTA_INSTALL_DIR}")
