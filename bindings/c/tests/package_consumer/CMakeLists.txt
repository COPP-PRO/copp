cmake_minimum_required(VERSION 3.16)
project(copp_package_consumer C)

find_package(copp CONFIG REQUIRED)

# Limit both version checks to the SDK selected above. A different installation
# on the host could otherwise satisfy the request for an incompatible version.
set(_sdk_dir "${copp_DIR}")
if(copp_VERSION_MAJOR EQUAL 0)
    set(_compatible "0.${copp_VERSION_MINOR}.0")
    if(copp_VERSION_MINOR GREATER 0)
        math(EXPR _previous_minor "${copp_VERSION_MINOR} - 1")
        set(_incompatible "0.${_previous_minor}.0")
    endif()
else()
    set(_compatible "${copp_VERSION_MAJOR}.0.0")
    math(EXPR _previous_major "${copp_VERSION_MAJOR} - 1")
    set(_incompatible "${_previous_major}.0.0")
endif()
if(DEFINED _incompatible)
    find_package(copp ${_incompatible} CONFIG QUIET PATHS "${_sdk_dir}" NO_DEFAULT_PATH)
    if(copp_FOUND)
        message(FATAL_ERROR "copp ${copp_VERSION} unexpectedly accepted a request for ${_incompatible}")
    endif()
endif()
find_package(copp ${_compatible} CONFIG REQUIRED PATHS "${_sdk_dir}" NO_DEFAULT_PATH)

add_executable(copp_package_consumer main.c)
target_link_libraries(copp_package_consumer PRIVATE copp::copp)

if(WIN32)
    add_custom_command(
        TARGET copp_package_consumer POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "$<TARGET_FILE:copp::copp>"
                "$<TARGET_FILE_DIR:copp_package_consumer>"
    )
endif()

enable_testing()
add_test(NAME copp_package_consumer_runs COMMAND copp_package_consumer)
