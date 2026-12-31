cmake_minimum_required(VERSION 3.16)
project(ckks_message_sim_compare LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 更稳一点
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# 找 SEAL
find_package(SEAL 4.1 REQUIRED)

add_executable(ckks_message_sim_compare
    ckks_message_sim_compare.cpp
)

# 兼容不同安装方式下的 target 名
if(TARGET SEAL::seal)
    target_link_libraries(ckks_message_sim_compare PRIVATE SEAL::seal)
elseif(TARGET SEAL::seal_shared)
    target_link_libraries(ckks_message_sim_compare PRIVATE SEAL::seal_shared)
else()
    message(FATAL_ERROR "Found SEAL package, but neither SEAL::seal nor SEAL::seal_shared target exists.")
endif()

# 编译优化
if(MSVC)
    target_compile_options(ckks_message_sim_compare PRIVATE /O2)
else()
    target_compile_options(ckks_message_sim_compare PRIVATE -O3)
endif()