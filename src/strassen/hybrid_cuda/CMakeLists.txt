cmake_minimum_required(VERSION 3.21)
project(hybrid_cuda_matmul LANGUAGES CXX)

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

option(HYBRID_ENABLE_CUDA "Use CUDA when a compiler is available" ON)
if(HYBRID_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
endif()

add_executable(hybrid_cuda main.cpp)
target_compile_features(hybrid_cuda PRIVATE cxx_std_17)
target_link_libraries(hybrid_cuda PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX)
set_target_properties(hybrid_cuda PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_BINARY_DIR}"
)

if(HYBRID_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_sources(hybrid_cuda PRIVATE cuda/multiply.cu)
    target_compile_features(hybrid_cuda PRIVATE cuda_std_17)
    set_target_properties(hybrid_cuda PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_link_libraries(hybrid_cuda PRIVATE CUDA::cudart)
else()
    message(STATUS "Building hybrid_cuda with the OpenMP CPU backend.")
    target_sources(hybrid_cuda PRIVATE cuda/unavailable.cpp)
endif()
