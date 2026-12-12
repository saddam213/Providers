# inject.cmake - adds the flmapi DLL to FastFlowLM's own CMake project without editing it.
# Pass it as -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=<this file> -DFLMAPI_DIR=<shim folder>. It runs once, at the
# top-level project() call, and defers the work to the end of the top-level CMakeLists.txt, when the flm target
# is complete: flmapi gets flm's sources (without main.cpp, server/, runner/ and pull/), include paths, definitions, options and libraries.

function(_flmapi_add_target)
    if(NOT TARGET flm)
        message(FATAL_ERROR "flmapi: the flm target does not exist")
    endif()
    get_target_property(_sources flm SOURCES)
    list(FILTER _sources EXCLUDE REGEX "(^|[/\\\\])src[/\\\\]main\\.cpp$")
    # The command line, the HTTP server and the downloader are not part of the library.
    list(FILTER _sources EXCLUDE REGEX "(^|[/\\\\])(server|runner|pull)[/\\\\]")
    add_library(flmapi SHARED ${_sources} "${FLMAPI_DIR}/flmapi.cpp")
    foreach(_property
            INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS COMPILE_FEATURES
            LINK_LIBRARIES LINK_OPTIONS LINK_DIRECTORIES
            CXX_STANDARD CXX_STANDARD_REQUIRED CXX_EXTENSIONS MSVC_RUNTIME_LIBRARY
            PRECOMPILE_HEADERS)
        get_target_property(_value flm ${_property})
        if(NOT "${_value}" MATCHES "NOTFOUND$")
            set_property(TARGET flmapi PROPERTY ${_property} "${_value}")
        endif()
    endforeach()
    get_target_property(_dependencies flm MANUALLY_ADDED_DEPENDENCIES)
    if(_dependencies)
        add_dependencies(flmapi ${_dependencies})
    endif()
    target_include_directories(flmapi PRIVATE "${FLMAPI_DIR}")
    target_compile_definitions(flmapi PRIVATE FLMAPI_BUILD)
    message(STATUS "flmapi: target added from the flm target")
endfunction()

cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _flmapi_add_target)
