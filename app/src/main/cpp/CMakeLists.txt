cmake_minimum_required(VERSION 3.22.1)
project(fusionlm CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(fusionlm SHARED
    gguf.cpp
    tokenizer.cpp
    model.cpp
    quant.cpp
    cpu_backend.cpp
    engine.cpp
    npu_neuron.cpp
    npu_nnapi.cpp
    npu_factory.cpp
    vulkan_backend.cpp
    hybrid_jni.cpp
)

target_compile_options(fusionlm PRIVATE -O2 -fvisibility=hidden -Wno-unused-function)
target_include_directories(hybridcore PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
target_link_options(fusionlm PRIVATE -Wl,-z,max-page-size=16384)
target_link_libraries(fusionlm PRIVATE android log vulkan dl)
