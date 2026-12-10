/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
/**
 * @file    preprocessing.h
 * @brief   ResNet-8 input preprocessing declarations - bilinear resize to model input dimensions.
 *
 * @author  Renesas Electronics
 * @date    2025
 * @version 1.0
 */

#ifndef PREPROCESSING_H
#define PREPROCESSING_H

#include <stdint.h>

/* Quantization parameters (scale / zero_point) for the model input tensor. */
#define INPUT_SCALE_SERVING_DEFAULT_INPUT_1_0            1.0f
#define INPUT_ZERO_POINT_SERVING_DEFAULT_INPUT_1_0        (-128)

/**
 * @brief Resize an RGB image with bilinear interpolation and quantize it for NN input.
 * @note  The resize has no antialiasing (see README Step 5.3): pass frames that are close to 32x32 for results
 *        that match inference.py (PIL resize antialiases when downscaling).
 * @param p_source_image Source image buffer in interleaved RGB byte format.
 * @param source_width Source image width in pixels.
 * @param source_height Source image height in pixels.
 * @param p_model_input Destination buffer for the resized, quantized INT8 model input tensor.
 * @param destination_width Destination image width in pixels.
 * @param destination_height Destination image height in pixels.
 */
void preprocess(const uint8_t *p_source_image,
                uint16_t source_width, uint16_t source_height,
                int8_t   *p_model_input,
                uint16_t destination_width, uint16_t destination_height);

#endif /* PREPROCESSING_H */