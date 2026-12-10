/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef POSTPROCESSING_H
#define POSTPROCESSING_H

#include <stdint.h>

/* Number of top predictions returned by postprocessing. */
#define TOP_K       (5)

/***********************************************************************************************************************
 * Function Name: dequantize_output_to_scores
 * Description  : Dequantizes an int8 output tensor to floating-point scores.
 *                dequantized_scores[i] = (quantized_output[i] - output_zero_point) * output_scale
 * Arguments    : p_quantized_output   - Pointer to int8 array of quantized model output values.
 *                _class_count         - Number of output classes.
 *                _output_scale        - Quantization scale factor.
 *                _output_zero_point   - Quantization zero-point offset.
 *                p_dequantized_scores - Pointer to float array to receive dequantized scores.
 * Return Value : None
 **********************************************************************************************************************/
void dequantize_output_to_scores(const int8_t *p_quantized_output,
                                 int _class_count,
                                 float _output_scale,
                                 int _output_zero_point,
                                 float *p_dequantized_scores);

/***********************************************************************************************************************
 * Function Name: postprocess
 * Description  : Dequantizes int8 logits and selects the top-k classes.
 *                Output arrays contain results sorted in descending score order.
 * Arguments    : p_quantized_output   - Pointer to int8 array of quantized model output values.
 *                _class_count         - Total number of output classes.
 *                _output_scale        - Quantization scale factor.
 *                _output_zero_point   - Quantization zero-point offset.
 *                _top_k_count         - Number of top results to return.
 *                p_top_indices        - Pointer to int array to receive top-k class indices.
 *                p_top_scores         - Pointer to float array to receive top-k scores.
 * Return Value : None
 **********************************************************************************************************************/
void postprocess(const int8_t *p_quantized_output,
                 int _class_count,
                 float _output_scale,
                 int _output_zero_point,
                 int _top_k_count,
                 int *p_top_indices,
                 float *p_top_scores);

#endif /* POSTPROCESSING_H */
