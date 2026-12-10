/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
/**********************************************************************************************************************
 * File Name    : postprocessing.h
 * Description  : EfficientViT-M0 (224x224 INT8) post-processing APIs.
 *
 * postprocess() consumes the model's INT8 1000-class logit vector and
 * produces the top-K (class_id, softmax probability) pairs, sorted by
 * descending probability.
 *
 *   logit_c = (q_c - MODEL_OUTPUT_ZERO_POINT) * MODEL_OUTPUT_SCALE
 *   prob_c  = softmax(logit_0 .. logit_999)  [c]
 *
 * All arithmetic runs in float32. The softmax subtracts the max logit
 * before exponentiating for numerical stability.
 *********************************************************************************************************************/

#ifndef POSTPROCESSING_H
#define POSTPROCESSING_H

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
 * Typedefs
 *********************************************************************************************************************/

/* Top-K classification result for a single image. class_id[k] is the ImageNet-1k class index (0..999).
 * probability[k] is the softmax probability (already normalised to [0, 1]).
 * Entries are sorted by descending probability. */
typedef struct
{
    int32_t class_id   [TOP_K_PREDICTIONS];
    float   probability[TOP_K_PREDICTIONS];
} TopKResult_t;

/**********************************************************************************************************************
 * Exported function prototypes
 *********************************************************************************************************************/

/*******************************************************************************************************************//**
 * @brief Dequantize one int8 logit to float32:
 *
 *          logit = (q - MODEL_OUTPUT_ZERO_POINT) * MODEL_OUTPUT_SCALE
 *
 * @param[in]  q_int8   Raw int8 logit as returned by the model.
 *
 * @retval     Dequantized float32 logit.
 **********************************************************************************************************************/
float dequantize_output(int8_t q_int8);

/*******************************************************************************************************************//**
 * @brief Post-processing entry point. Dequantizes the MODEL_OUTPUT_CLASSES-length INT8 logit vector to float32,
 * computes a numerically-stable softmax, and fills p_result with the TOP_K_PREDICTIONS highest-probability classes
 * in descending order.
 *
 * @param[in]  p_output_int8   Model output vector, MODEL_OUTPUT_CLASSES int8 logits. Must not be NULL.
 * @param[out] p_scores        Scratch buffer of MODEL_OUTPUT_CLASSES float32 dequantized logits / softmax
 *                             probabilities. Overwritten. Must not be NULL.
 * @param[out] p_result        Top-K classification result. Must not be NULL.
 *
 * @retval     None. The function returns without writing if any pointer is NULL.
 **********************************************************************************************************************/
void postprocess(const int8_t *p_output_int8,
                 float        *p_scores,
                 TopKResult_t *p_result);

#ifdef __cplusplus
}
#endif

#endif /* POSTPROCESSING_H */
