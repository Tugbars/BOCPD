cmake_minimum_required(VERSION 3.16)
project(BOCPD C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# This has to be called here, in the top directory, for ctest to find the tests
# when it is run from the top of the build tree
enable_testing()

# Build tests
add_subdirectory(test)
