/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**********************************************************************************************************************
 * File Name    : preprocessing.c
 * Description  : DeepLabV3 (257x257 INT8) pre-processing: fixed-point bilinear resize, [-1, 1] normalize, and
 *                INT8 quantize.
 *********************************************************************************************************************/

/**********************************************************************************************************************
 * Includes
 *********************************************************************************************************************/
#include <math.h>

#include "preprocessing.h"
#include "model_metadata.h"

/**********************************************************************************************************************
 * Macro definitions
 *********************************************************************************************************************/

/* Fixed-point bilinear coefficients. The resize uses 11-bit weights and a two-pass (horizontal then vertical)
 * accumulation with staged shifts so the on-device result is bit-identical to the host preprocessing used for
 * calibration and validation (source dimensions >= model input, i.e. the downscaling case seen on device). */
#define RESIZE_COEF_BITS        (11)
#define RESIZE_COEF_SCALE       (1 << RESIZE_COEF_BITS)     /* 2048 */

/* Staged shifts of the vertical pass: ((b * (h >> PRESHIFT)) >> V_SHIFT), the two rows are then summed, rounded
 * by OUT_ROUND and divided by 2^OUT_SHIFT. */
#define RESIZE_H_PRESHIFT       (4)
#define RESIZE_V_SHIFT          (16)
#define RESIZE_OUT_ROUND        (2)
#define RESIZE_OUT_SHIFT        (2)

/* uint8 pixel range and the mid-point used to normalize it to [-1, 1]. */
#define PIXEL_VALUE_MAX         (255)
#define NORMALIZE_MID_VALUE     (127.5f)

/**********************************************************************************************************************
 * Private function prototypes
 *********************************************************************************************************************/
static int8_t  quantize_channel_f32(float _pixel_f32);
static int32_t round_half_even_f(float _value);

/**********************************************************************************************************************
 * Private functions
 *********************************************************************************************************************/

/*******************************************************************************************************************//**
 * @brief Shared normalize + quantize step; used both from the uint8 entry point and from the bilinear resize loop.
 *
 * @param[in]  _pixel_f32  Source pixel channel value in the range [0, 255].
 *
 * @retval     Quantized value, saturated to the int8 range.
 **********************************************************************************************************************/
static int8_t quantize_channel_f32(float _pixel_f32)
{
    float   _normalized;
    float   _scaled;
    int32_t _quant_val;

    /* Normalize [0, 255] to [-1, 1], then apply the model input scale and zero-point. */
    _normalized = (_pixel_f32 / NORMALIZE_MID_VALUE) - 1.0f;
    _scaled     = (_normalized / MODEL_INPUT_SCALE) + (float)MODEL_INPUT_ZERO_POINT;

    _quant_val = (int32_t)nearbyintf(_scaled);

    /* Saturate to the int8 range. */
    if (_quant_val < INT8_MIN)
    {
        _quant_val = INT8_MIN;
    }
    else if (_quant_val > INT8_MAX)
    {
        _quant_val = INT8_MAX;
    }
    else
    {
        /* value already inside int8 range */
    }

    return (int8_t)_quant_val;
}

/*******************************************************************************************************************//**
 * @brief Round-half-to-even, matching the host weight rounding.
 *
 * @param[in]  _value  Value to round.
 *
 * @retval     Nearest integer to _value; ties go to the even integer.
 **********************************************************************************************************************/
static int32_t round_half_even_f(float _value)
{
    return (int32_t)lrintf(_value);
}

/**********************************************************************************************************************
 * Exported functions
 *********************************************************************************************************************/

/*******************************************************************************************************************//**
 * @brief Pre-processing entry point. Bilinear-resizes the source image to MODEL_INPUT_W x MODEL_INPUT_H, normalizes
 * each channel to [-1, 1], and INT8-quantizes the result.
 *
 * @param[in]  p_src_rgb888   Source RGB buffer, HWC layout, _src_h x _src_w x 3 uint8. Must not be NULL.
 * @param[in]  _src_w         Source image width in pixels (must be >= 1).
 * @param[in]  _src_h         Source image height in pixels (must be >= 1).
 * @param[out] p_dst_int8     Destination int8 buffer, size >= MODEL_INPUT_ELEMENTS. Must not be NULL.
 *
 * @retval     None. The function returns without writing if a pointer is NULL or a dimension is not positive.
 **********************************************************************************************************************/
void preprocess(const uint8_t *p_src_rgb888,
                int32_t        _src_w,
                int32_t        _src_h,
                int8_t        *p_dst_int8)
{
    /* Horizontal source column indices and 11-bit weights, computed once per call. */
    static int32_t s_src_x0_idx[MODEL_INPUT_W];
    static int32_t s_src_x1_idx[MODEL_INPUT_W];
    static int32_t s_weight_x0[MODEL_INPUT_W];
    static int32_t s_weight_x1[MODEL_INPUT_W];

    double  _scale_x;
    double  _scale_y;
    int32_t _dst_x;
    int32_t _dst_y;
    int32_t _channel;

    /* Reject invalid buffers or dimensions; nothing is written in this case. */
    if ((NULL == p_src_rgb888) || (NULL == p_dst_int8)
        || (_src_w <= 0) || (_src_h <= 0))
    {
        return;
    }

    /* Source pixels covered by one destination pixel, per axis. */
    _scale_x = (double)_src_w / (double)MODEL_INPUT_W;
    _scale_y = (double)_src_h / (double)MODEL_INPUT_H;

    /* Pre-compute the horizontal sampling offsets and weights. */
    for (_dst_x = 0; _dst_x < MODEL_INPUT_W; _dst_x++)
    {
        float   _frac_x = (float)((((double)_dst_x + 0.5) * _scale_x) - 0.5);
        int32_t _src_x  = (int32_t)floorf(_frac_x);

        _frac_x -= (float)_src_x;

        /* Clamp to the left edge: no interpolation outside the image. */
        if (_src_x < 0)
        {
            _src_x  = 0;
            _frac_x = 0.0f;
        }

        /* Clamp to the right edge: no interpolation outside the image. */
        if (_src_x >= (_src_w - 1))
        {
            _src_x  = _src_w - 1;
            _frac_x = 0.0f;
        }

        s_src_x0_idx[_dst_x] = _src_x;
        s_src_x1_idx[_dst_x] = (_src_x < (_src_w - 1)) ? (_src_x + 1) : (_src_w - 1);
        s_weight_x1[_dst_x]  = round_half_even_f(_frac_x * (float)RESIZE_COEF_SCALE);
        s_weight_x0[_dst_x]  = round_half_even_f((1.0f - _frac_x) * (float)RESIZE_COEF_SCALE);
    }

    for (_dst_y = 0; _dst_y < MODEL_INPUT_H; _dst_y++)
    {
        float   _frac_y = (float)((((double)_dst_y + 0.5) * _scale_y) - 0.5);
        int32_t _src_y  = (int32_t)floorf(_frac_y);
        int32_t _src_y0;
        int32_t _src_y1;
        int32_t _weight_y0;
        int32_t _weight_y1;
        size_t  _row0_offset;
        size_t  _row1_offset;

        _frac_y -= (float)_src_y;

        /* Clamp to the top edge: no interpolation outside the image. */
        if (_src_y < 0)
        {
            _src_y  = 0;
            _frac_y = 0.0f;
        }

        /* Clamp to the bottom edge: no interpolation outside the image. */
        if (_src_y >= (_src_h - 1))
        {
            _src_y  = _src_h - 1;
            _frac_y = 0.0f;
        }

        /* The two source rows and their 11-bit vertical weights for this destination row. */
        _src_y0    = _src_y;
        _src_y1    = (_src_y < (_src_h - 1)) ? (_src_y + 1) : (_src_h - 1);
        _weight_y1 = round_half_even_f(_frac_y * (float)RESIZE_COEF_SCALE);
        _weight_y0 = round_half_even_f((1.0f - _frac_y) * (float)RESIZE_COEF_SCALE);

        _row0_offset = (size_t)_src_y0 * (size_t)_src_w * (size_t)MODEL_INPUT_CHANNELS;
        _row1_offset = (size_t)_src_y1 * (size_t)_src_w * (size_t)MODEL_INPUT_CHANNELS;

        for (_dst_x = 0; _dst_x < MODEL_INPUT_W; _dst_x++)
        {
            const int32_t _col0_idx    = s_src_x0_idx[_dst_x];
            const int32_t _col1_idx    = s_src_x1_idx[_dst_x];
            const int32_t _weight_x0   = s_weight_x0[_dst_x];
            const int32_t _weight_x1   = s_weight_x1[_dst_x];
            const size_t  _col0_offset = (size_t)_col0_idx * (size_t)MODEL_INPUT_CHANNELS;
            const size_t  _col1_offset = (size_t)_col1_idx * (size_t)MODEL_INPUT_CHANNELS;
            const size_t  _dst_offset  = (((size_t)_dst_y * (size_t)MODEL_INPUT_W) + (size_t)_dst_x)
                                         * (size_t)MODEL_INPUT_CHANNELS;

            for (_channel = 0; _channel < MODEL_INPUT_CHANNELS; _channel++)
            {
                /* The four source pixels surrounding the sampling point, for this colour channel. */
                const int32_t _top_left     = (int32_t)p_src_rgb888[_row0_offset + _col0_offset + (size_t)_channel];
                const int32_t _top_right    = (int32_t)p_src_rgb888[_row0_offset + _col1_offset + (size_t)_channel];
                const int32_t _bottom_left  = (int32_t)p_src_rgb888[_row1_offset + _col0_offset + (size_t)_channel];
                const int32_t _bottom_right = (int32_t)p_src_rgb888[_row1_offset + _col1_offset + (size_t)_channel];

                /* Horizontal pass: each row scaled by 2^11. */
                const int32_t _horiz_top    = (_top_left * _weight_x0) + (_top_right * _weight_x1);
                const int32_t _horiz_bottom = (_bottom_left * _weight_x0) + (_bottom_right * _weight_x1);

                /* Vertical pass: staged 11-bit fixed-point combine ((b*(h>>4))>>16), summed and rounded down
                 * by 2. */
                const int32_t _vert_top      = ((_horiz_top >> RESIZE_H_PRESHIFT) * _weight_y0) >> RESIZE_V_SHIFT;
                const int32_t _vert_bottom   = ((_horiz_bottom >> RESIZE_H_PRESHIFT) * _weight_y1) >> RESIZE_V_SHIFT;
                int32_t       _resized_pixel = (_vert_top + _vert_bottom + RESIZE_OUT_ROUND) >> RESIZE_OUT_SHIFT;

                /* Saturate to the uint8 pixel range before normalize + quantize. */
                if (_resized_pixel < 0)
                {
                    _resized_pixel = 0;
                }
                if (_resized_pixel > PIXEL_VALUE_MAX)
                {
                    _resized_pixel = PIXEL_VALUE_MAX;
                }

                p_dst_int8[_dst_offset + (size_t)_channel] = quantize_channel_f32((float)_resized_pixel);
            }
        }
    }
}


