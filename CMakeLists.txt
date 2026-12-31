cmake_minimum_required(VERSION 3.28)

project(ImageProcessor LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES 86)

set(IMAGE_PROCESSOR_SOURCES
    src/main.cpp
    src/Image.cpp
    src/ImageIO.cpp
    src/grayscale.cpp
    src/adjustments.cpp
    src/filters.cpp
    src/edge_detection.cpp
    src/benchmark.cpp
    src/hough.cpp
    src/roi.cpp
    src/lane_detection.cpp
    src/drawing.cpp
)

set(IMAGE_PROCESSOR_CUDA_SOURCES
    src/cuda/grayscale.cu
    src/cuda/filters.cu
    src/cuda/adjustments.cu
    src/cuda/edge_detection.cu
)

add_executable(image_processor
    ${IMAGE_PROCESSOR_SOURCES}
    ${IMAGE_PROCESSOR_CUDA_SOURCES}
)

target_include_directories(image_processor PRIVATE
    include
    third_party
)

file(GLOB_RECURSE FORMAT_FILES CONFIGURE_DEPENDS
    src/*.cpp src/*.h src/*.hpp src/*.cu src/*.cuh
    include/*.h include/*.hpp include/*.cuh
    tests/*.cpp tests/*.h tests/*.hpp
)

add_custom_target(format
    COMMAND clang-format -i ${FORMAT_FILES}
    VERBATIM
)

add_custom_target(format-check
    COMMAND clang-format --dry-run --Werror ${FORMAT_FILES}
    VERBATIM
)

add_custom_target(tidy
    COMMAND clang-tidy -p "${CMAKE_CURRENT_BINARY_DIR}" ${IMAGE_PROCESSOR_SOURCES}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    VERBATIM
)
