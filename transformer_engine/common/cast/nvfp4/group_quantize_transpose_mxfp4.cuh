/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 * 
 * Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Modified by Hygon Information Technology Co., Ltd., 2026.
 ************************************************************************/

/*! \file group_quantize_transpose_mxfp4.cuh
 *  \brief HIP MXFP4 group quantize over contiguous dim-0 splits.
 */

#ifndef TRANSFORMER_ENGINE_GROUP_QUANTIZE_TRANSPOSE_MXFP4_CUH_
#define TRANSFORMER_ENGINE_GROUP_QUANTIZE_TRANSPOSE_MXFP4_CUH_

#if defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#include <vector>

#include "../../common.h"
#include "quantize_mxfp4.cuh"
#include "quantize_transpose_mxfp4.cuh"

namespace transformer_engine {
namespace dispatch {
namespace mxfp4 {

inline void group_quantize_transpose(const Tensor &input, const Tensor *noop,
                                     std::vector<Tensor *> &output_list,
                                     const size_t *split_sections, size_t num_tensors,
                                     QuantizationConfig *quant_config, cudaStream_t stream) {
  NVTE_CHECK(num_tensors == output_list.size(),
             "Number of output tensors should match number of tensors.");
  NVTE_CHECK(input.has_data(), "Cannot quantize tensor without rowwise data.");
  NVTE_CHECK(quant_config == nullptr || !quant_config->nvfp4_2d_quantization,
             "2D quantization is not supported for HIP MXFP4 group quantize.");

  const size_t cols = input.flat_last_dim();
  const size_t input_rows = input.flat_first_dim();
  size_t row_offset = 0;
  const size_t input_elem_bytes = typeToNumBits(input.dtype()) / 8;

  for (size_t i = 0; i < num_tensors; ++i) {
    const size_t rows = split_sections[i];
    if (rows == 0) {
      continue;
    }
    NVTE_CHECK(row_offset + rows <= input_rows,
               "split_sections exceed the input first dimension.");

    Tensor *output = output_list[i];
    NVTE_CHECK(output != nullptr, "Output tensor pointer is null.");
    NVTE_CHECK(output->has_data() || output->has_columnwise_data(),
               "At least one of rowwise or columnwise output must be allocated.");

    Tensor split_input;
    split_input.scaling_mode = input.scaling_mode;
    auto *split_dptr = reinterpret_cast<void *>(
        reinterpret_cast<char *>(input.data.dptr) + row_offset * cols * input_elem_bytes);
    split_input.data = SimpleTensor(split_dptr, std::vector<size_t>{rows, cols}, input.dtype());

    if (output->has_columnwise_data()) {
      quantize_transpose_mxfp4(split_input, noop, output, stream,
                               /*use_2d_quantization=*/false, quant_config);
    } else {
      quantize_rowwise(split_input, noop, output, stream, quant_config);
    }

    row_offset += rows;
  }

  NVTE_CHECK(row_offset == input_rows,
             "sum(split_sections) must equal the input first dimension.");
}

}  // namespace mxfp4
}  // namespace dispatch
}  // namespace transformer_engine

#endif  // defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#endif  // TRANSFORMER_ENGINE_GROUP_QUANTIZE_TRANSPOSE_MXFP4_CUH_
