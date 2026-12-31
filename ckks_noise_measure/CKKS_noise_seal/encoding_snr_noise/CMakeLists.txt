cmake_minimum_required(VERSION 3.16)
project(encoding_amplitude_benchmark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(SEAL REQUIRED CONFIG)

add_executable(encoding_amplitude_benchmark encoding_amplitude_benchmark.cpp)

if(TARGET SEAL::seal)
    target_link_libraries(encoding_amplitude_benchmark PRIVATE SEAL::seal)
elseif(TARGET SEAL::seal_shared)
    target_link_libraries(encoding_amplitude_benchmark PRIVATE SEAL::seal_shared)
elseif(TARGET SEAL::seal_static)
    target_link_libraries(encoding_amplitude_benchmark PRIVATE SEAL::seal_static)
else()
    message(FATAL_ERROR "No usable SEAL target found (expected one of SEAL::seal / SEAL::seal_shared / SEAL::seal_static)")
endif()