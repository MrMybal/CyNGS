# Third-party dependencies of CyNGS (MIT only, zero network downloads).
#   doctest::doctest (tests only): third_party/doctest/doctest.h (MIT).

if(CYNGS_BUILD_TESTS AND NOT TARGET doctest::doctest)
    set(CYNGS_DOCTEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/doctest" CACHE PATH
        "Directory containing doctest.h (default: CyNGS's third_party/doctest)")
    if(NOT EXISTS "${CYNGS_DOCTEST_DIR}/doctest.h")
        message(FATAL_ERROR "CyNGS: ${CYNGS_DOCTEST_DIR}/doctest.h not found (CYNGS_DOCTEST_DIR)")
    endif()
    add_library(cyngs_doctest INTERFACE)
    cmake_path(GET CYNGS_DOCTEST_DIR FILENAME _cyngs_doctest_leaf)
    if(_cyngs_doctest_leaf STREQUAL "doctest")
        cmake_path(GET CYNGS_DOCTEST_DIR PARENT_PATH _cyngs_doctest_inc)
    else()
        set(_cyngs_doctest_inc "${PROJECT_BINARY_DIR}/cyngs_doctest_include")
        file(MAKE_DIRECTORY "${_cyngs_doctest_inc}/doctest")
        file(CONFIGURE OUTPUT "${_cyngs_doctest_inc}/doctest/doctest.h"
            CONTENT "#include \"${CYNGS_DOCTEST_DIR}/doctest.h\"\n")
    endif()
    target_include_directories(cyngs_doctest SYSTEM INTERFACE "${_cyngs_doctest_inc}")
    add_library(doctest::doctest ALIAS cyngs_doctest)
endif()
