# NEXUS MLIR compiler skeleton (spec §19.5/§19.6)
#
# STATUS: skeleton — requires an LLVM/MLIR source tree to build.
#   cmake -B build -G Ninja \
#     -DMLIR_DIR=<llvm-build>/lib/cmake/mlir \
#     -DLLVM_DIR=<llvm-build>/lib/cmake/llvm
#   cmake --build build
#
# The executable cost model these passes call already exists and is tested:
#   python3 ../nexus_graph.py --selftest

cmake_minimum_required(VERSION 3.20)
project(NexusMLIR LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)

find_package(MLIR REQUIRED CONFIG)
find_package(LLVM REQUIRED CONFIG)

include(TableGen)
include(AddLLVM)
include(AddMLIR)

set(NEXUS_TD_FILES
    NexusGraphOps.td
    NexusTensorOps.td
    NexusFlowOps.td
    Passes.td)

# tablegen targets (dialect .h.inc/.cpp.inc generation) would be declared
# here once the dialect skeleton is wired to a real MLIR build.

add_llvm_executable(nexus-mlir NexusCompiler.cpp)
llvm_update_compile_flags(nexus-mlir)
target_link_libraries(nexus-mlir PRIVATE
    MLIRIR
    MLIRPass
    MLIRSupport
    LLVMSupport)
