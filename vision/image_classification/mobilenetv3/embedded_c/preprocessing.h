/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef PREPROCESSING_H
#define PREPROCESSING_H

#include <stdint.h>

/***********************************************************************************************************************
 * Function Name: preprocess
 * Description  : Preprocessing pipeline for MobileNetV3-Small INT8.
 *                Performs bilinear resize of source image to model resolution (192x192),
 *                then quantizes to int8: q = clamp(pixel - 128, -128, 127).
 *                The model has a built-in Rescaling(1/127.5, offset -1) layer, so no external normalization is needed.
 * Arguments    : p_source_image_hwc      - Pointer to uint8 HWC source image [source_height x source_width x 3].
 *                _source_width           - Width of the source image in pixels.
 *                _source_height          - Height of the source image in pixels.
 *                p_quantized_input_tensor- Pointer to int8 HWC output tensor [192 x 192 x 3].
 * Return Value : None
 **********************************************************************************************************************/
void preprocess(const uint8_t *p_source_image_hwc,
                int _source_width,
                int _source_height,
                int8_t *p_quantized_input_tensor);

#endif /* PREPROCESSING_H */
