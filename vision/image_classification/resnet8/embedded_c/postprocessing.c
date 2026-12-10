/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
/**
 * @file    postprocessing.c
 * @brief   ResNet-8 output postprocessing - top-1 and top-k class selection.
 *
 * @author  Renesas Electronics
 * @date    2025
 * @version 1.0
 */

#include "postprocessing.h"
#include "model_metadata.h"

#include <stddef.h>

/**
 * @brief Backward-compatible helper for homogeneous quantized outputs.
 */
static float io_dequantize_value(int8_t x, float scale, int zero_point) {
    return ((float)(x) - (float)zero_point) * scale;
}

#define NN_POSTPROCESS_NEG_INF         (-3.4e38F)
#define NN_POSTPROCESS_INVALID_INDEX    (UINT32_MAX)

/**
 * @brief Dequantize a raw INT8 model output tensor and find the top-1 and top-k classes.
 * @details Dequantizes each score using the model's output scale/zero-point, then scans
 *          the resulting buffer once for the best class, and builds an insertion-sorted
 *          top-k result table when requested by the caller.
 * @param[in]  p_model_output    Pointer to the raw INT8 model output tensor.
 * @param[in]  class_count     Number of valid entries in p_model_output.
 * @param[in]  p_class_names   Optional class-label table aligned with p_model_output (may be NULL).
 * @param[out] p_top1_result     Optional destination for the best-scoring class result (may be NULL).
 * @param[in]  top_k_count     Number of ranked results to populate in p_top_k_results.
 * @param[out] p_top_k_results   Optional destination array for ranked class results (may be NULL).
 */
void postprocess(const int8_t              *p_model_output,
                 uint32_t                   class_count,
                 const char * const        *p_class_names,
                 NN_Postprocess_Result_t   *p_top1_result,
                 uint32_t                   top_k_count,
                 NN_Postprocess_Result_t   *p_top_k_results)
{
    uint32_t class_index;
    uint32_t rank_index;
    float p_class_scores[MODEL_OUTPUT_SIZE];

    /* Exit early when the input tensor is not usable. */
    if ((NULL == p_model_output) || (0U == class_count))
    {
        return;
    }

    if (class_count > (uint32_t)MODEL_OUTPUT_SIZE)
    {
        class_count = (uint32_t)MODEL_OUTPUT_SIZE;
    }

    /* Dequantize the raw INT8 scores into floating-point classification scores. */
    for (class_index = 0U; class_index < class_count; class_index++)
    {
        p_class_scores[class_index] = io_dequantize_value(p_model_output[class_index],
                                                           OUTPUT_SCALE_STATEFULPARTITIONEDCALL_1_0,
                                                           OUTPUT_ZERO_POINT_STATEFULPARTITIONEDCALL_1_0);
    }

    /* Scan once to identify the single best class. */
    if (NULL != p_top1_result)
    {
        uint32_t best_class_index = 0U;
        float    best_score = p_class_scores[0];

        for (class_index = 1U; class_index < class_count; class_index++)
        {
            if (p_class_scores[class_index] > best_score)
            {
                best_score = p_class_scores[class_index];
                best_class_index = class_index;
            }
        }

        p_top1_result->top1_index      = best_class_index;
        p_top1_result->top1_score      = best_score;
        p_top1_result->p_top1_class_name = (NULL != p_class_names) ? p_class_names[best_class_index] : NULL;
    }

    /* Build the ordered top-k table when the caller requests it. */
    if ((NULL != p_top_k_results) && (0U != top_k_count))
    {
        const uint32_t result_count = (top_k_count < class_count) ? top_k_count : class_count;
        float current_score;
        uint32_t insert_position;

        /* Seed all result slots with an invalid entry and the lowest score sentinel. */
        for (rank_index = 0U; rank_index < result_count; rank_index++)
        {
            p_top_k_results[rank_index].top1_index = NN_POSTPROCESS_INVALID_INDEX;
            p_top_k_results[rank_index].top1_score = NN_POSTPROCESS_NEG_INF;
            p_top_k_results[rank_index].p_top1_class_name = NULL;
        }

        /* Insert each class into the ranked list if its score is high enough. */
        for (class_index = 0U; class_index < class_count; class_index++)
        {
            current_score = p_class_scores[class_index];
            insert_position = result_count;

            /* Find the first rank where the current score should be inserted. */
            for (rank_index = 0U; rank_index < result_count; rank_index++)
            {
                if (current_score > p_top_k_results[rank_index].top1_score)
                {
                    insert_position = rank_index;
                    break;
                }
            }

            /* Shift lower-ranked entries down and place the new candidate. */
            if (insert_position < result_count)
            {
                for (rank_index = result_count - 1U; rank_index > insert_position; rank_index--)
                {
                    p_top_k_results[rank_index] = p_top_k_results[rank_index - 1U];
                }

                p_top_k_results[insert_position].top1_index = class_index;
                p_top_k_results[insert_position].top1_score = current_score;
                p_top_k_results[insert_position].p_top1_class_name = (NULL != p_class_names) ? p_class_names[class_index] : NULL;
            }
        }
    }
}
