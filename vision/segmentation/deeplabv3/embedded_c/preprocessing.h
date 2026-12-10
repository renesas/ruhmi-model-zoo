/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**********************************************************************************************************************
 * File Name    : preprocessing.h
 * Description  : DeepLabV3 (257x257 INT8) pre-processing API.
 *
 * preprocess() consumes an RGB image (HWC uint8) at its native resolution and produces the model's int8 input
 * tensor by running:
 *   1. Bilinear resize to MODEL_INPUT_W x MODEL_INPUT_H.
 *   2. Per-channel normalize to [-1, 1].
 *   3. INT8 quantize with the model's input scale and zero-point.
 *********************************************************************************************************************/

#ifndef PREPROCESSING_H
#define PREPROCESSING_H

/**********************************************************************************************************************
 * Includes
 *********************************************************************************************************************/
#include <stdint.h>
#include <stddef.h>

#include "model_metadata.h"

#ifdef __cplusplus
extern "C" {
#endif

/**********************************************************************************************************************
 * Exported function prototypes
 *********************************************************************************************************************/

/*******************************************************************************************************************//**
 * @brief Pre-processing entry point. Bilinear-resizes the source image to MODEL_INPUT_W x MODEL_INPUT_H, normalizes
 * each channel to [-1, 1], and INT8-quantizes the result.
 *
 * @param[in]  p_src_rgb888   Source RGB buffer, HWC layout, _src_h x _src_w x 3 uint8. Must not be NULL.
 * @param[in]  _src_w         Source image width in pixels (must be >= 1).
 * @param[in]  _src_h         Source image height in pixels (must be >= 1).
 * @param[out] p_dst_int8     Destination int8 buffer, size >= MODEL_INPUT_ELEMENTS. Must not be NULL.
 *
 * @retval     None. The function returns without writing if a pointer is NULL or a dimension is not positive.
 **********************************************************************************************************************/
void preprocess(const uint8_t *p_src_rgb888,
                int32_t        _src_w,
                int32_t        _src_h,
                int8_t        *p_dst_int8);

#ifdef __cplusplus
}
#endif

#endif /* PREPROCESSING_H */


