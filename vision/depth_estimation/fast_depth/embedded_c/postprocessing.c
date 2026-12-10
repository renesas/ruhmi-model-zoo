/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @file postprocessing.c
 * @brief FastDepth (224x224 INT8) post-processing:
 *          1. per-pixel INT8 -> float32 dequantize (meters);
 *          2. min / max / mean summary over the 224x224 depth map,
 *             reported in millimeters (uint32_t) so the driver can do a
 *             direct integer comparison against the host reference;
 *          3. postprocess() entry point that runs (1) then (2).
 */

#include <math.h>
#include <string.h>

#include "postprocessing.h"
#include "model_metadata.h"

/**
 * @brief Convert one quantized model output value to metric depth.
 *
 * @param _q_int8 Quantized depth value from the model output tensor.
 * @return Dequantized depth in meters.
 */
float dequantize_output(int8_t _q_int8)
{
    return ((float)_q_int8 - (float)MODEL_OUTPUT_ZERO_POINT) * MODEL_OUTPUT_SCALE;
}

/**
 * @brief Dequantize the model output tensor into a float depth map.
 *
 * @param p_output_int8 Model output tensor in HWC layout.
 * @param p_depthmap_m Destination depth-map buffer with MODEL_DEPTHMAP_ELEMENTS entries.
 */
void compute_depth_map(const int8_t *p_output_int8,
                       float        *p_depthmap_m)
{
    size_t _pixel_idx;

    if ((NULL == p_output_int8) || (NULL == p_depthmap_m))
    {
        return;
    }

    for (_pixel_idx = 0; _pixel_idx < (size_t)MODEL_DEPTHMAP_ELEMENTS; _pixel_idx++)
    {
        p_depthmap_m[_pixel_idx] = ((float)p_output_int8[_pixel_idx]
                                    - (float)MODEL_OUTPUT_ZERO_POINT)
                                   * MODEL_OUTPUT_SCALE;
    }
}

/**
 * @brief Clamp a depth value and convert it to integer millimeters.
 *
 * @param _depth_m Depth value in meters.
 * @return Clamped depth in rounded millimeters.
 */
static uint32_t clamp_and_convert_to_mm(float _depth_m)
{
    float _clamped;
    float _depth_millimeters;

    _clamped = _depth_m;
    if (0.0f > _clamped)
    {
        _clamped = 0.0f;
    }
    if (MAX_PLAUSIBLE_DEPTH_M < _clamped)
    {
        _clamped = MAX_PLAUSIBLE_DEPTH_M;
    }

    _depth_millimeters = _clamped * 1000.0f;
    return (uint32_t)(_depth_millimeters + 0.5f);
}

/**
 * @brief Calculate minimum, maximum, and mean depth for a depth map.
 *
 * Values are clamped to [0, MAX_PLAUSIBLE_DEPTH_M] before conversion to
 * millimeters.
 *
 * @param p_depthmap_m Input depth map in meters with MODEL_DEPTHMAP_ELEMENTS entries.
 * @param p_summary Destination for minimum, maximum, and mean depth in millimeters.
 */
void summarize_depth_map(const float       *p_depthmap_m,
                         DepthMapSummary_t *p_summary)
{
    float  _minimum_depth_meters;
    float  _maximum_depth_meters;
    float  _mean_depth_meters;
    double _sum_depth_meters;
    size_t _pixel_index;
    float  _depth_value;

    if ((NULL == p_depthmap_m) || (NULL == p_summary))
    {
        return;
    }

    _minimum_depth_meters = p_depthmap_m[0];
    _maximum_depth_meters = p_depthmap_m[0];
    _sum_depth_meters = 0.0;

    for (_pixel_index = 0; _pixel_index < (size_t)MODEL_DEPTHMAP_ELEMENTS; _pixel_index++)
    {
        _depth_value = p_depthmap_m[_pixel_index];
        if (_depth_value < _minimum_depth_meters)
        {
            _minimum_depth_meters = _depth_value;
        }
        if (_depth_value > _maximum_depth_meters)
        {
            _maximum_depth_meters = _depth_value;
        }
        _sum_depth_meters += (double)_depth_value;
    }

    _mean_depth_meters = (float)(_sum_depth_meters / (double)MODEL_DEPTHMAP_ELEMENTS);

    p_summary->_minimum_depth_mm = clamp_and_convert_to_mm(_minimum_depth_meters);
    p_summary->_maximum_depth_mm = clamp_and_convert_to_mm(_maximum_depth_meters);
    p_summary->_mean_depth_mm = clamp_and_convert_to_mm(_mean_depth_meters);
}

/**
 * @brief Dequantize model output and calculate its depth summary.
 *
 * @param p_output_int8 Model output tensor in HWC layout.
 * @param p_depthmap_m Destination depth-map buffer with MODEL_DEPTHMAP_ELEMENTS entries.
 * @param p_summary Destination for minimum, maximum, and mean depth in millimeters.
 */
void postprocess(const int8_t      *p_output_int8,
                 float             *p_depthmap_m,
                 DepthMapSummary_t *p_summary)
{
    if ((NULL == p_output_int8) || (NULL == p_depthmap_m) || (NULL == p_summary))
    {
        return;
    }

    compute_depth_map(p_output_int8, p_depthmap_m);
    summarize_depth_map(p_depthmap_m, p_summary);
}
