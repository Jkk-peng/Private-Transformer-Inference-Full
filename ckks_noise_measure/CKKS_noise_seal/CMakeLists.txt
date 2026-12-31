cmake_minimum_required(VERSION 3.16)
project(ckks_error_benchmark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(SEAL REQUIRED CONFIG)

add_executable(ckks_error_benchmark ckks_error_benchmark.cpp)

if(TARGET SEAL::seal)
    target_link_libraries(ckks_error_benchmark PRIVATE SEAL::seal)
elseif(TARGET SEAL::seal_shared)
    target_link_libraries(ckks_error_benchmark PRIVATE SEAL::seal_shared)
elseif(TARGET SEAL::seal_static)
    target_link_libraries(ckks_error_benchmark PRIVATE SEAL::seal_static)
else()
    message(FATAL_ERROR "No usable SEAL target found")
endif()