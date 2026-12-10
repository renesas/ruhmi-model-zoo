/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @file postprocessing.h
 * @brief FastDepth (224x224 INT8) post-processing APIs.
 *
 * postprocess() consumes the model's INT8 output tensor and produces:
 *   - a per-pixel float32 metric depth map (meters), and
 *   - a depth-map summary (min, max, mean depth) reported in millimeters.
 *
 * The dequantization formula is:
 *   depth_m = (q_int8 - MODEL_OUTPUT_ZERO_POINT) * MODEL_OUTPUT_SCALE
 * evaluated in float32.
 */

#ifndef POSTPROCESSING_H
#define POSTPROCESSING_H

#include <stdint.h>
#include <stddef.h>

#include "model_metadata.h"

#ifdef __cplusplus
extern "C" {
#endif


typedef struct
{
    uint32_t _minimum_depth_mm;
    uint32_t _maximum_depth_mm;
    uint32_t _mean_depth_mm;
} DepthMapSummary_t;

/**********************************************************************************************************************
 * Function Name: dequantize_output
 * Description  : Dequantize one int8 depth logit to float32 meters:
 *                depth_m = (q - MODEL_OUTPUT_ZERO_POINT) * MODEL_OUTPUT_SCALE.
 * Arguments    : _q_int8 - Raw int8 depth value from the model output tensor.
 * Return Value : Dequantized depth, in meters.
 *********************************************************************************************************************/
float dequantize_output(int8_t _q_int8);

/**********************************************************************************************************************
 * Function Name: compute_depth_map
 * Description  : Dequantize the model's INT8 output tensor into a float32 metric
 *                depth map (meters).
 * Arguments    : p_output_int8  - Model output, HWC layout,
 *                                MODEL_OUTPUT_H x MODEL_OUTPUT_W x 1.
 *                p_depthmap_m  - Depth map buffer, size >=
 *                                MODEL_DEPTHMAP_ELEMENTS float32.
 * Return Value : None.
 *********************************************************************************************************************/
void compute_depth_map(const int8_t *p_output_int8,
                       float        *p_depthmap_m);

/**********************************************************************************************************************
 * Function Name: summarize_depth_map
 * Description  : Compute (min, max, mean) depth in millimeters over the full
 *                MODEL_OUTPUT_H x MODEL_OUTPUT_W depth map. All arithmetic runs in
 *                float32. Predicted depths are clamped to [0, MAX_PLAUSIBLE_DEPTH_M]
 *                before conversion to millimeters so the returned uint32_t always
 *                fits and spurious negative values are excluded from the summary.
 * Arguments    : p_depthmap_m - Float32 depth map from compute_depth_map, size
 *                               MODEL_DEPTHMAP_ELEMENTS.
 *                p_summary    - Depth-map summary in millimeters.
 * Return Value : None.
 *********************************************************************************************************************/
void summarize_depth_map(const float       *p_depthmap_m,
                         DepthMapSummary_t *p_summary);

/**********************************************************************************************************************
 * Function Name: postprocess
 * Description  : Post-processing entry point. Runs compute_depth_map followed by
 *                summarize_depth_map in one call.
 * Arguments    : p_output_int8  - Model output, HWC layout,
 *                                MODEL_OUTPUT_H x MODEL_OUTPUT_W x 1.
 *                p_depthmap_m  - Depth map buffer, size >=
 *                                MODEL_DEPTHMAP_ELEMENTS float32.
 *                p_summary    - Depth-map summary in millimeters.
 * Return Value : None.
 *********************************************************************************************************************/
void postprocess(const int8_t      *p_output_int8,
                 float             *p_depthmap_m,
                 DepthMapSummary_t *p_summary);

#ifdef __cplusplus
}
#endif

#endif /* POSTPROCESSING_H */
