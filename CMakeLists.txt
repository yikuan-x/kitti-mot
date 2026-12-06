cmake_minimum_required(VERSION 3.18)
project(kitti_mot LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# No -ffast-math: NaN/inf checks and exact tie behaviour must survive optimisation.
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)
find_package(GTest REQUIRED)

# ---- core library: geometry, NMS, pre/post-processing, Kalman, Hungarian, SORT, KITTI I/O.
# Needs neither CUDA nor TensorRT, so every core test runs without a GPU.
add_library(mot_core STATIC
  src/geometry.cpp src/nms.cpp src/preprocess.cpp src/postprocess.cpp
  src/kalman_filter.cpp src/ekf.cpp src/hungarian.cpp src/sort_tracker.cpp
  src/kitti_io.cpp src/config.cpp src/stats.cpp)
target_include_directories(mot_core PUBLIC include)
target_link_libraries(mot_core PUBLIC ${OpenCV_LIBS} Eigen3::Eigen yaml-cpp)

# ---- TensorRT wrapper (optional: configure with -DMOT_WITH_TRT=OFF for a CPU-only build)
option(MOT_WITH_TRT "Build the TensorRT/CUDA detector" ON)
if(MOT_WITH_TRT)
  find_package(CUDAToolkit REQUIRED)
  find_library(NVINFER_LIB nvinfer REQUIRED)
  find_path(NVINFER_INC NvInfer.h REQUIRED)
  add_library(mot_trt STATIC src/trt_engine.cpp)
  target_include_directories(mot_trt PUBLIC include ${NVINFER_INC})
  target_link_libraries(mot_trt PUBLIC mot_core ${NVINFER_LIB} CUDA::cudart)
endif()

add_executable(mot_run src/mot_run.cpp)
target_link_libraries(mot_run PRIVATE mot_core)
if(MOT_WITH_TRT)
  target_link_libraries(mot_run PRIVATE mot_trt)
  target_compile_definitions(mot_run PRIVATE MOT_WITH_TRT=1)
endif()

add_executable(hungarian_cli tools/hungarian_cli.cpp)
target_link_libraries(hungarian_cli PRIVATE mot_core)

# ---- tests (suite name == CTest regex used in the course handout)
enable_testing()
include(GoogleTest)
function(mot_add_test target)
  add_executable(${target} ${ARGN})
  target_link_libraries(${target} PRIVATE mot_core GTest::gtest GTest::gtest_main)
  gtest_discover_tests(${target} DISCOVERY_TIMEOUT 60)
endfunction()

mot_add_test(test_geometry tests/test_geometry.cpp)
mot_add_test(test_nms tests/test_nms.cpp)
mot_add_test(test_preprocess tests/test_preprocess.cpp)
mot_add_test(test_postprocess tests/test_postprocess.cpp)
mot_add_test(test_kalman tests/test_kalman.cpp)
mot_add_test(test_hungarian tests/test_hungarian.cpp)
mot_add_test(test_sort tests/test_sort.cpp)
mot_add_test(test_kitti_io tests/test_kitti_io.cpp)
mot_add_test(test_config tests/test_config.cpp)

# Python cross-checks (independent reference implementations)
find_program(PYTHON3 python3)
add_test(NAME HungarianScipy
  COMMAND ${PYTHON3} ${CMAKE_SOURCE_DIR}/tools/check_hungarian.py --cli $<TARGET_FILE:hungarian_cli> --cases 400 --seed 12345
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

if(MOT_WITH_TRT)
  # ②a: same input tensor through ONNX Runtime (Python) and TensorRT FP32 (C++).
  add_executable(test_trt tests/test_trt.cpp)
  target_link_libraries(test_trt PRIVATE mot_trt)
  add_test(NAME TrtRefTensor
    COMMAND ${PYTHON3} ${CMAKE_SOURCE_DIR}/tools/ref_pipeline.py dump-tensor
            --onnx models/yolox_s.onnx --image data/kitti_tracking/training/image_02/0017/000000.png
            --out outputs/trt_check/ref_tensor
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(TrtRefTensor PROPERTIES FIXTURES_SETUP trt_ref LABELS gpu)
  add_test(NAME TrtFp32VsOnnx
    COMMAND test_trt --engine models/yolox_s_fp32.engine --ref outputs/trt_check/ref_tensor
                     --report outputs/trt_check/trt_fp32_vs_onnx.json
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(TrtFp32VsOnnx PROPERTIES FIXTURES_REQUIRED trt_ref LABELS gpu)
  add_test(NAME TrtContract
    COMMAND test_trt --engine models/yolox_s_fp32.engine --contract-only
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(TrtContract PROPERTIES LABELS gpu)
  add_test(NAME TrtFp16Contract
    COMMAND test_trt --engine models/yolox_s_fp16.engine --contract-only
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(TrtFp16Contract PROPERTIES LABELS gpu)
endif()
