# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.
#
# Build of the header-only library, the C++ examples and the test suite.

cmake_minimum_required(VERSION 3.18)

# Must precede project(): enabling CUDA otherwise initializes CMAKE_CUDA_ARCHITECTURES to the
# compiler default (e.g. 52), which can fail to JIT on drivers older than the toolkit
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_LESS 3.24)
        set(CMAKE_CUDA_ARCHITECTURES 75;80;86)
    else()
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
endif()

project(cuda_mpc VERSION 1.5.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(CUDA_MPC_BUILD_EXAMPLES "Build all 8 CUDA MPC examples" ON)

# ============================================
#      HEADER-ONLY CUDA MPC LIBRARY TARGET
# ============================================
add_library(cuda_mpc INTERFACE)
add_library(cuda_mpc::cuda_mpc ALIAS cuda_mpc)

target_include_directories(cuda_mpc INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Only the flag the headers require is propagated to consumers. Optimization and math-mode
# flags stay the consumer's choice (recommended: -O3 --use_fast_math --ftz=true, see README).
target_compile_options(cuda_mpc INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Recommended flags, applied PRIVATE to this repository's own examples and tests
function(cuda_mpc_add_executable NAME SRC OUT_DIR)
    add_executable(${NAME} ${SRC})
    target_link_libraries(${NAME} PRIVATE cuda_mpc::cuda_mpc)
    target_compile_options(${NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --ftz=true>
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    )
    set_target_properties(${NAME} PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        RUNTIME_OUTPUT_DIRECTORY "${OUT_DIR}"
    )
endfunction()

# ============================================
#      STANDALONE EXAMPLES
# ============================================
if(CUDA_MPC_BUILD_EXAMPLES)
    set(CUDA_MPC_EXAMPLES
        pendulum
        cartpole
        truck
        truck_parking
        quadpend
        car_parking
        swarm
        rocket
    )

    foreach(EX ${CUDA_MPC_EXAMPLES})
        cuda_mpc_add_executable(example_${EX} examples/${EX}/main.cu "${CMAKE_BINARY_DIR}/examples")
    endforeach()
endif()

# ============================================
#      REGRESSION TESTS
# ============================================
# Build with -DCUDA_MPC_BUILD_TESTS=ON, then run `ctest --output-on-failure` (needs a CUDA GPU),
# or run everything (build + C++ + Python + examples) with `python3 tests/run_all_tests.py`.
option(CUDA_MPC_BUILD_TESTS "Build the CUDA MPC regression tests and register them with CTest" OFF)
if(CUDA_MPC_BUILD_TESTS)
    enable_testing()
    set(CUDA_MPC_TESTS
        test_layout_paths
        test_metric_invariance
        test_error_handling
        test_affine_soc
        test_nonlinear_inequality
        test_auto_passive
        test_clean_api
        test_complementarity
        test_sqp_early_exit
        test_multi_branch
        test_nonlinear_cost
        test_extra_vars
        test_device_solve
        test_device_rows
        test_neural_network
        test_neural_solver
    )
    foreach(T ${CUDA_MPC_TESTS})
        cuda_mpc_add_executable(${T} tests/${T}.cu "${CMAKE_BINARY_DIR}/tests")
        add_test(NAME ${T} COMMAND ${T})
    endforeach()
    cuda_mpc_add_executable(test_neural_solver_2 tests/test_neural_solver.cu "${CMAKE_BINARY_DIR}/tests")
    target_compile_definitions(test_neural_solver_2 PRIVATE PART=2) # the other half, built in parallel
    add_test(NAME test_neural_solver_2 COMMAND test_neural_solver_2)

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(NAME python_constraints
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_constraints_and_python.py)
        add_test(NAME python_complementarity
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_complementarity_python.py)
        add_test(NAME python_api
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python_api.py)
        add_test(NAME python_errors
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python_errors.py)
        add_test(NAME python_help
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python_help.py)
        add_test(NAME python_examples_helper
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python_examples.py)
        add_test(NAME python_multi_branch
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_multi_branch_python.py)
        add_test(NAME python_nonlinear_cost
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nonlinear_cost_python.py)
        add_test(NAME python_extra_vars
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_extra_vars_python.py)
        add_test(NAME python_device_solve
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_device_solve_python.py)
        add_test(NAME python_neural
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_neural_python.py)
        add_test(NAME python_functions
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python_functions.py)
        add_test(NAME python_max_horizon
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_max_horizon.py)
        foreach(PYEX rocket_landing_py orbital_docking_py parallel_parking_py reverse_parking_rotated_py u_parking_homotopy_py racing_overtake_homotopy_py racing_overtake_curved_homotopy_py mpcc_racing_py drift_parking_py
                quad_flip_circle_py quad_moving_intercept_py quad_safety_bubble_py unitree_g1_walk_py
                unitree_g1_box_push_py franka_peg_in_hole_py franka_pick_and_insert_py franka_taskspace_fk_py)
            add_test(NAME python_example_${PYEX}
                     COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/examples/${PYEX}.py)
        endforeach()
        execute_process(COMMAND ${Python3_EXECUTABLE} -c "import torch; assert torch.cuda.is_available()"
                        RESULT_VARIABLE NO_TORCH OUTPUT_QUIET ERROR_QUIET)
        if(NO_TORCH EQUAL 0)
            foreach(PYEX quad_learned_map_py racing_learned_grip_py)
                add_test(NAME python_example_${PYEX}
                         COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/examples/${PYEX}.py)
            endforeach()
        endif()
        execute_process(COMMAND ${Python3_EXECUTABLE} -c "import jax; assert jax.default_backend() == 'gpu'"
                        RESULT_VARIABLE NO_JAX OUTPUT_QUIET ERROR_QUIET)
        if(NO_JAX EQUAL 0)
            add_test(NAME python_example_quad_learned_map_jax_py
                     COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/examples/quad_learned_map_jax_py.py)
        endif()
        foreach(FLIP back front)
            add_test(NAME python_example_unitree_g1_${FLIP}flip_py
                     COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/examples/unitree_g1_flip_py.py --flip ${FLIP})
        endforeach()
        if(CUDA_MPC_BUILD_EXAMPLES)
            add_test(NAME verify_examples
                     COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_examples.py
                             --build-dir ${CMAKE_BINARY_DIR})
        endif()
    endif()
endif()

# ============================================
#      INSTALL RULES
# ============================================
include(GNUInstallDirs)
install(TARGETS cuda_mpc EXPORT cuda_mpcTargets)
install(DIRECTORY include/cuda_mpc DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT cuda_mpcTargets
    FILE cuda_mpcConfig.cmake
    NAMESPACE cuda_mpc::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cuda_mpc
)

