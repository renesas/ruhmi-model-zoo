/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @file preprocessing.h
 * @brief FastDepth (224x224 INT8) pre-processing API.
 *
 * preprocess() consumes an RGB image (HWC uint8) at its native resolution
 * and produces the model's int8 input tensor by running:
 *   1. Fixed-point bilinear resize to MODEL_INPUT_W x MODEL_INPUT_H.
 *   2. Per-channel normalize to [0, 1] (pixel / 255.0).
 *   3. INT8 quantize with the model's input scale and zero-point.
 */

#ifndef PREPROCESSING_H
#define PREPROCESSING_H

#include <stdint.h>
#include <stddef.h>

#include "model_metadata.h"

#ifdef __cplusplus
extern "C" {
#endif

/**********************************************************************************************************************
 * Function Name: quantize_input
 * Description  : Normalize + quantize one uint8 pixel channel to int8.
 * Arguments    : _pixel_u8 - Source uint8 pixel channel value.
 * Return Value : Quantized int8 value ready to be written to the model input.
 *********************************************************************************************************************/
int8_t quantize_input(uint8_t _pixel_u8);

/**********************************************************************************************************************
 * Function Name: preprocess
 * Description  : Pre-processing entry point. Bilinear-resizes the source image to
 *                MODEL_INPUT_W x MODEL_INPUT_H, normalizes each channel to [0, 1],
 *                and INT8-quantizes the result.
 * Arguments    : p_src_rgb888  - Source RGB buffer, HWC layout, _src_h x _src_w x 3
 *                               uint8. Must not be NULL.
 *                _src_w       - Source image width  in pixels (must be >= 1).
 *                _src_h       - Source image height in pixels (must be >= 1).
 *                p_dst_int8    - Destination int8 buffer, size >=
 *                               MODEL_INPUT_ELEMENTS. Must not be NULL.
 * Return Value : None.
 *********************************************************************************************************************/
void preprocess(const uint8_t *p_src_rgb888,
                int            _src_w,
                int            _src_h,
                int8_t        *p_dst_int8);

#ifdef __cplusplus
}
#endif

#endif /* PREPROCESSING_H */
