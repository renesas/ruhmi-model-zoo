/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
/**********************************************************************************************************************
 * File Name    : preprocessing.h
 * Description  : EfficientViT-M0 (224x224 INT8) pre-processing API.
 *
 * preprocess() consumes an RGB image (HWC uint8) at its native resolution
 * and produces the model's int8 input tensor by running:
 *   1. PIL-compatible bicubic resize (Catmull-Rom a=-0.5 kernel,
 *      half-pixel centres, anti-aliasing filter scaling for downscales)
 *      from src to RESIZE_SIZE x RESIZE_SIZE uint8.
 *   2. Centre-crop to MODEL_INPUT_H x MODEL_INPUT_W (upper-left =
 *      (CROP_TOP, CROP_LEFT)).
 *   3. Per-pixel float32 normalise: x = (pixel / 255 - mean) / std with
 *      the ImageNet mean/std constants defined in model_metadata.h.
 *   4. INT8 quantise with the model's input scale and zero-point.
 *
 * The resize uses the same kernel, half-pixel-centre convention, filter
 * scaling and 22-bit fixed-point accumulation as PIL's bicubic resampler
 * (libImaging/Resample.c).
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
 * @brief Pre-processing entry point. Bicubic-resizes the source image to RESIZE_SIZE x RESIZE_SIZE, centre-crops to
 * MODEL_INPUT_H x MODEL_INPUT_W, applies ImageNet normalisation and INT8 quantises into the model input tensor.
 *
 * @param[in]  p_src_rgb888   Source RGB buffer, HWC layout, src_h x src_w x 3 uint8. Must not be NULL.
 * @param[in]  src_w          Source image width in pixels (>= 1).
 * @param[in]  src_h          Source image height in pixels (>= 1).
 * @param[out] p_dst_int8     Destination int8 buffer, size >= MODEL_INPUT_ELEMENTS. Must not be NULL.
 *
 * @retval     None. The function returns without writing if a pointer is NULL or a dimension is invalid.
 **********************************************************************************************************************/
void preprocess(const uint8_t *p_src_rgb888,
                int32_t        src_w,
                int32_t        src_h,
                int8_t        *p_dst_int8);

#ifdef __cplusplus
}
#endif

#endif /* PREPROCESSING_H */
