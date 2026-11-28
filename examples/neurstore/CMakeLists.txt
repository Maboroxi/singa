#
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# Local NeurStore storage example. This target is independent of SINGA's core
# libraries and only reuses the Protobuf/SWIG/Python tools found for SINGA.
IF("${CMAKE_CURRENT_BINARY_DIR}" STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}")
  MESSAGE(FATAL_ERROR "USE_ONNX_STORAGE requires an out-of-source build. Configure with a build directory outside the source tree.")
ENDIF()

SET(NS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
SET(NS_GEN "${CMAKE_CURRENT_BINARY_DIR}/generated")
FILE(MAKE_DIRECTORY "${NS_GEN}")

# Eigen is a system header dependency; do not use a checkout from another tree.
FIND_PATH(NEURSTORE_EIGEN_INCLUDE_DIR Eigen/Core PATH_SUFFIXES eigen3)
IF(NOT NEURSTORE_EIGEN_INCLUDE_DIR)
  MESSAGE(FATAL_ERROR "Eigen/Core was not found. Install system Eigen or set NEURSTORE_EIGEN_INCLUDE_DIR.")
ENDIF()

# Root CMake already located Protobuf. The uppercase names remain as fallbacks
# for the USE_MODULES branch, which assigns them directly.
SET(NS_PROTOBUF_INCLUDE_DIRS "${Protobuf_INCLUDE_DIRS}")
IF(NOT NS_PROTOBUF_INCLUDE_DIRS)
  SET(NS_PROTOBUF_INCLUDE_DIRS "${PROTOBUF_INCLUDE_DIR}")
ENDIF()
SET(NS_PROTOBUF_LIBRARIES "${Protobuf_LIBRARIES}")
IF(NOT NS_PROTOBUF_LIBRARIES)
  SET(NS_PROTOBUF_LIBRARIES "${PROTOBUF_LIBRARY}")
ENDIF()

# The ONNX schema is kept next to the storage implementation and compiled into
# the build tree; never depend on generated files under the source tree.
ADD_CUSTOM_COMMAND(
  OUTPUT "${NS_GEN}/onnx.pb.cc" "${NS_GEN}/onnx.pb.h"
  COMMAND "${Protobuf_PROTOC_EXECUTABLE}"
          "--cpp_out=${NS_GEN}" -I "${NS_ROOT}/schema" "${NS_ROOT}/schema/onnx.proto"
  DEPENDS "${NS_ROOT}/schema/onnx.proto" VERBATIM)

# Storage core: shared bases, quantized residual codec, index cache, router,
# HNSW index and the checked file facade. No PostgreSQL or ONNX Runtime code.
ADD_LIBRARY(singa_onnx_storage STATIC
  "${NS_ROOT}/src/storage.cpp"
  "${NS_ROOT}/src/codec.cpp"
  "${NS_ROOT}/src/neurstore/cache/index_cache_manager.cpp"
  "${NS_ROOT}/src/neurstore/compress/index/quantized_hnsw_hnswlib.cpp"
  "${NS_ROOT}/src/neurstore/compress/index/router/single_index_router.cpp"
  "${NS_ROOT}/src/neurstore/compress/method/delta_quant_compress.cpp"
  "${NS_ROOT}/src/neurstore/compress/strategy/standard_nbits_strategy.cpp"
  "${NS_ROOT}/src/neurstore/compress/strategy/strategy.cpp"
  "${NS_ROOT}/src/neurstore/compress/utils/bit_utils.cpp"
  "${NS_ROOT}/src/neurstore/compress/utils/matrix_utils.cpp"
  "${NS_ROOT}/src/neurstore/utils/model.cpp"
  "${NS_ROOT}/src/neurstore/utils/tensor.cpp"
  "${NS_GEN}/onnx.pb.cc")

SET_TARGET_PROPERTIES(singa_onnx_storage PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)
# AVX2/FMA apply to the storage core only, not to the rest of SINGA.
TARGET_COMPILE_OPTIONS(singa_onnx_storage PRIVATE -mavx2 -mfma)
TARGET_INCLUDE_DIRECTORIES(singa_onnx_storage PRIVATE
  "${NS_ROOT}/include"
  "${NS_GEN}"
  "${NEURSTORE_EIGEN_INCLUDE_DIR}"
  ${NS_PROTOBUF_INCLUDE_DIRS})
TARGET_LINK_LIBRARIES(singa_onnx_storage PUBLIC ${NS_PROTOBUF_LIBRARIES})

# Python 3 only: build the separate SWIG module into SINGA's package tree.
# The storage core above is still built when Python bindings are disabled.
IF(USE_PYTHON AND USE_PYTHON3)
  SET(NS_PY "${CMAKE_BINARY_DIR}/python/singa")
  FILE(MAKE_DIRECTORY "${NS_PY}")
  ADD_CUSTOM_COMMAND(
    OUTPUT "${NS_GEN}/neurstore_wrap.cxx" "${NS_PY}/neurstore_wrap.py"
    COMMAND "${SWIG_EXECUTABLE}" -c++ -python -py3
            "-I${NS_ROOT}/include" -outdir "${NS_PY}"
            -o "${NS_GEN}/neurstore_wrap.cxx" "${NS_ROOT}/bindings/neurstore.i"
    DEPENDS "${NS_ROOT}/bindings/neurstore.i"
            "${NS_ROOT}/include/singa/io/neurstore.h" VERBATIM)
  ADD_LIBRARY(_neurstore_wrap MODULE "${NS_GEN}/neurstore_wrap.cxx")
  TARGET_INCLUDE_DIRECTORIES(_neurstore_wrap PRIVATE
    "${NS_ROOT}/include" ${PYTHON_INCLUDE_DIRS})
  TARGET_LINK_LIBRARIES(_neurstore_wrap singa_onnx_storage ${PYTHON_LIBRARIES})
  SET_TARGET_PROPERTIES(_neurstore_wrap PROPERTIES
    PREFIX "" LIBRARY_OUTPUT_DIRECTORY "${NS_PY}")
ENDIF()
