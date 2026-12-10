/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
/**
 * @file    postprocessing.h
 * @brief   ResNet-8 output postprocessing declarations - top-1 and top-k class selection.
 *
 * @author  Renesas Electronics
 * @date    2025
 * @version 1.0
 */

#ifndef POSTPROCESSING_H
#define POSTPROCESSING_H

#include <stdint.h>

/* Quantization parameters (scale / zero_point) for the model output tensor. */
#define OUTPUT_SCALE_STATEFULPARTITIONEDCALL_1_0         0.00390625f
#define OUTPUT_ZERO_POINT_STATEFULPARTITIONEDCALL_1_0     (-128)

typedef struct
{
    uint32_t     top1_index;       /**< Index of the class with highest score */
    float        top1_score;       /**< Score (probability) of the top-1 class */
    const char   *p_top1_class_name;  /**< Pointer to class label string, or NULL */
} NN_Postprocess_Result_t;

/**
 * @brief Dequantize a model output tensor and find the top-1 and top-k classes.
 * @param p_model_output Pointer to the raw INT8 model output tensor.
 * @param class_count Number of valid entries in @p p_model_output.
 * @param p_class_names Optional class-label table aligned with @p p_model_output.
 * @param p_top1_result Optional destination for the best-scoring class.
 * @param top_k_count Number of ranked results to populate in @p p_top_k_results.
 * @param p_top_k_results Optional destination array for ranked class results.
 */
void postprocess(const int8_t              *p_model_output,
                 uint32_t                   class_count,
                 const char * const        *p_class_names,
                 NN_Postprocess_Result_t   *p_top1_result,
                 uint32_t                   top_k_count,
                 NN_Postprocess_Result_t   *p_top_k_results);

#endif /* POSTPROCESSING_H */
