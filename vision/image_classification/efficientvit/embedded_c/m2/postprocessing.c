/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
/**********************************************************************************************************************
 * File Name    : postprocessing.c
 * Description  : EfficientViT-M0 (224x224 INT8) post-processing:
 *                  1. per-class INT8 -> float32 dequantize;
 *                  2. numerically-stable softmax over the 1000-class logit vector (subtract max, exp, divide by
 *                     sum);
 *                  3. top-K selection (K = TOP_K_PREDICTIONS) sorted by descending probability.
 *********************************************************************************************************************/

/**********************************************************************************************************************
 * Includes
 *********************************************************************************************************************/
#include <math.h>
#include <stddef.h>

#include "postprocessing.h"
#include "model_metadata.h"

/**********************************************************************************************************************
 * Private function prototypes
 *********************************************************************************************************************/
static void dequantize_logits(const int8_t *p_output_int8,
                              float        *p_logits);
static void softmax(float *p_logits);
static void select_top_k(const float  *p_probs,
                         TopKResult_t *p_result);

/**********************************************************************************************************************
 * Private functions
 *********************************************************************************************************************/

/*******************************************************************************************************************//**
 * @brief Dequantize the whole INT8 logit vector to float32 using the model's output quantization parameters.
 *
 * @param[in]  p_output_int8   Model output vector, MODEL_OUTPUT_CLASSES int8 logits.
 * @param[out] p_logits        Destination float32 logit vector, MODEL_OUTPUT_CLASSES entries.
 *
 * @retval     None.
 **********************************************************************************************************************/
static void dequantize_logits(const int8_t *p_output_int8,
                              float        *p_logits)
{
    size_t _class_idx;

    for (_class_idx = 0; _class_idx < (size_t)MODEL_OUTPUT_CLASSES; _class_idx++)
    {
        p_logits[_class_idx] = ((float)p_output_int8[_class_idx] - (float)MODEL_OUTPUT_ZERO_POINT)
                               * MODEL_OUTPUT_SCALE;
    }
}

/*******************************************************************************************************************//**
 * @brief In-place numerically-stable softmax over the MODEL_OUTPUT_CLASSES logit vector (subtract max, exp, divide
 * by sum).
 *
 * @param[in,out] p_logits   Float32 logits on entry; softmax probabilities on return.
 *
 * @retval     None.
 **********************************************************************************************************************/
static void softmax(float *p_logits)
{
    float  _max_logit;
    float  _sum_exp;
    size_t _class_idx;

    /* Find the largest logit; subtracting it keeps expf() from overflowing. */
    _max_logit = p_logits[0];
    for (_class_idx = 1; _class_idx < (size_t)MODEL_OUTPUT_CLASSES; _class_idx++)
    {
        if (p_logits[_class_idx] > _max_logit)
        {
            _max_logit = p_logits[_class_idx];
        }
        else
        {
            /* Current maximum is unchanged. */
        }
    }

    /* Exponentiate the shifted logits and accumulate their sum. */
    _sum_exp = 0.0f;
    for (_class_idx = 0; _class_idx < (size_t)MODEL_OUTPUT_CLASSES; _class_idx++)
    {
        p_logits[_class_idx] = expf(p_logits[_class_idx] - _max_logit);
        _sum_exp            += p_logits[_class_idx];
    }

    /* Normalise so the probabilities sum to 1 (guarded against a zero sum). */
    if (_sum_exp > 0.0f)
    {
        for (_class_idx = 0; _class_idx < (size_t)MODEL_OUTPUT_CLASSES; _class_idx++)
        {
            p_logits[_class_idx] /= _sum_exp;
        }
    }
    else
    {
        /* Degenerate distribution: leave the values unnormalised. */
    }
}

/*******************************************************************************************************************//**
 * @brief Select the TOP_K_PREDICTIONS highest-probability entries from p_probs, sorted by descending probability.
 *
 * Uses a small K-slot buffer scanned linearly across the 1000 classes:
 *   - initialise the buffer with the first K probabilities and track the minimum slot;
 *   - for each remaining class, replace the minimum slot if the new probability is larger, then rescan for the
 *     new minimum;
 *   - sort the K-slot buffer in descending order (insertion sort).
 *
 * O(N*K + K^2), which for N=1000 and K=5 is ~5030 comparisons.
 *
 * @param[in]  p_probs    Softmax probabilities, MODEL_OUTPUT_CLASSES entries.
 * @param[out] p_result   Top-K class ids and probabilities in descending order.
 *
 * @retval     None.
 **********************************************************************************************************************/
static void select_top_k(const float  *p_probs,
                         TopKResult_t *p_result)
{
    int32_t _class_idx;
    int32_t _slot_idx;
    int32_t _min_slot;
    int32_t _prev_idx;
    int32_t _key_id;
    float   _min_prob;
    float   _key_prob;

    /* Seed the buffer with the first K classes. */
    for (_slot_idx = 0; _slot_idx < TOP_K_PREDICTIONS; _slot_idx++)
    {
        p_result->class_id[_slot_idx]    = _slot_idx;
        p_result->probability[_slot_idx] = p_probs[_slot_idx];
    }

    /* Locate the slot that currently holds the smallest probability. */
    _min_slot = 0;
    _min_prob = p_result->probability[0];
    for (_slot_idx = 1; _slot_idx < TOP_K_PREDICTIONS; _slot_idx++)
    {
        if (p_result->probability[_slot_idx] < _min_prob)
        {
            _min_prob = p_result->probability[_slot_idx];
            _min_slot = _slot_idx;
        }
        else
        {
            /* Current minimum is unchanged. */
        }
    }

    /* Scan the remaining classes; replace the minimum slot whenever a larger probability is found. */
    for (_class_idx = TOP_K_PREDICTIONS; _class_idx < MODEL_OUTPUT_CLASSES; _class_idx++)
    {
        if (p_probs[_class_idx] > _min_prob)
        {
            p_result->class_id[_min_slot]    = _class_idx;
            p_result->probability[_min_slot] = p_probs[_class_idx];

            /* Rescan the buffer for the new minimum slot. */
            _min_slot = 0;
            _min_prob = p_result->probability[0];
            for (_slot_idx = 1; _slot_idx < TOP_K_PREDICTIONS; _slot_idx++)
            {
                if (p_result->probability[_slot_idx] < _min_prob)
                {
                    _min_prob = p_result->probability[_slot_idx];
                    _min_slot = _slot_idx;
                }
                else
                {
                    /* Current minimum is unchanged. */
                }
            }
        }
        else
        {
            /* Probability does not beat the current minimum; skip this class. */
        }
    }

    /* Insertion sort: descending by probability. */
    for (_slot_idx = 1; _slot_idx < TOP_K_PREDICTIONS; _slot_idx++)
    {
        _key_prob = p_result->probability[_slot_idx];
        _key_id   = p_result->class_id[_slot_idx];
        _prev_idx = _slot_idx - 1;

        while ((_prev_idx >= 0) && (p_result->probability[_prev_idx] < _key_prob))
        {
            p_result->probability[_prev_idx + 1] = p_result->probability[_prev_idx];
            p_result->class_id   [_prev_idx + 1] = p_result->class_id   [_prev_idx];
            _prev_idx--;
        }
        p_result->probability[_prev_idx + 1] = _key_prob;
        p_result->class_id   [_prev_idx + 1] = _key_id;
    }
}

/**********************************************************************************************************************
 * Exported functions
 *********************************************************************************************************************/

/*******************************************************************************************************************//**
 * @brief Dequantize one int8 logit to float32 using the model's output quantization parameters.
 *
 * @param[in]  q_int8   Raw int8 logit as returned by the model.
 *
 * @retval     Dequantized float32 logit: (q_int8 - MODEL_OUTPUT_ZERO_POINT) * MODEL_OUTPUT_SCALE.
 **********************************************************************************************************************/
float dequantize_output(int8_t q_int8)
{
    return ((float)q_int8 - (float)MODEL_OUTPUT_ZERO_POINT) * MODEL_OUTPUT_SCALE;
}

/*******************************************************************************************************************//**
 * @brief Post-processing entry point. Dequantizes the INT8 logits, applies softmax and selects the top-K classes.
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
                 TopKResult_t *p_result)
{
    /* Reject invalid buffers; nothing is written in this case. */
    if ((NULL == p_output_int8) || (NULL == p_scores) || (NULL == p_result))
    {
        return;
    }
    else
    {
        /* Buffers are valid; continue. */
    }

    /* Step 1: dequantize; Step 2: softmax; Step 3: top-K selection. */
    dequantize_logits(p_output_int8, p_scores);
    softmax(p_scores);
    select_top_k(p_scores, p_result);
}

