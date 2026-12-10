/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @file preprocessing.c
 * @brief FastDepth (224x224 INT8) pre-processing: fixed-point bilinear resize,
 *        [0, 1] normalize, and INT8 quantize.
 *
 * The normalization step is ``pixel / 255.0`` (no mean/std subtraction).
 */

#include <math.h>

#include "preprocessing.h"
#include "model_metadata.h"

/* Fixed-point bilinear coefficients. The resize uses 11-bit weights and a
 * two-pass (horizontal then vertical) accumulation with staged shifts so the
 * on-device result is bit-identical to the host preprocessing used for
 * calibration and validation (source dimensions >= model input, i.e. the
 * downscaling case seen on device). */
#define RESIZE_COEF_BITS   11
#define RESIZE_COEF_SCALE  (1 << RESIZE_COEF_BITS)        /* 2048 */

/**
 * @brief Normalize a pixel channel and quantize it to the model input type.
 *
 * Shared by the uint8 entry point and the bilinear resize loop.
 *
 * @param _pixel_f32 Source pixel channel value.
 * @return Quantized int8 value.
 */
static int8_t quantize_channel_f32(float _pixel_f32)
{
    float   _normalized_pixel_value;
    float   _scaled_quantized_value;
    int32_t _quantized_value;

    _normalized_pixel_value = _pixel_f32 / 255.0f;
    _scaled_quantized_value = _normalized_pixel_value / MODEL_INPUT_SCALE
                            + (float)MODEL_INPUT_ZERO_POINT;

    _quantized_value = (int32_t)nearbyintf(_scaled_quantized_value);

    if (-128 > _quantized_value)
    {
        _quantized_value = -128;
    }
    else if (127 < _quantized_value)
    {
        _quantized_value = 127;
    }
    else
    {
        /* value already inside int8 range */
    }

    return (int8_t)_quantized_value;
}

/**
 * @brief Normalize and quantize one uint8 pixel channel.
 *
 * @param _pixel_u8 Source pixel channel value.
 * @return Quantized int8 value for the model input tensor.
 */
int8_t quantize_input(uint8_t _pixel_u8)
{
    return quantize_channel_f32((float)_pixel_u8);
}

/**
 * @brief Round a floating-point value using round-half-to-even.
 *
 * This matches the host-side weight rounding.
 *
 * @param _value Value to round.
 * @return Rounded integer value.
 */
static int round_half_even_f(float _value)
{
    return (int)lrintf(_value);
}

/**
 * @brief Resize, normalize, and quantize an RGB image for model input.
 *
 * Uses fixed-point bilinear resizing to the model input dimensions, then
 * normalizes channels to [0, 1] and quantizes them to int8.
 *
 * @param p_src_rgb888 Source RGB image in HWC layout, at least _src_w * _src_h * 3 bytes.
 * @param _src_w Source image width in pixels; must be positive.
 * @param _src_h Source image height in pixels; must be positive.
 * @param p_dst_int8 Destination buffer with capacity for MODEL_INPUT_ELEMENTS values.
 */
void preprocess(const uint8_t *p_src_rgb888,
                int            _src_w,
                int            _src_h,
                int8_t        *p_dst_int8)
{
    /* Horizontal source offsets and 11-bit weights, computed once per call. */
    static int _horizontal_source_x_index_left[MODEL_INPUT_W];
    static int _horizontal_source_x_index_right[MODEL_INPUT_W];
    static int _horizontal_weight_left[MODEL_INPUT_W];
    static int _horizontal_weight_right[MODEL_INPUT_W];

    double _horizontal_resize_scale;
    double _vertical_resize_scale;
    int    _destination_x_index;
    int    _destination_y_index;
    int    _channel_index;

    if ((NULL == p_src_rgb888) || (NULL == p_dst_int8)
        || (0 >= _src_w) || (0 >= _src_h))
    {
        return;
    }

    _horizontal_resize_scale = (double)_src_w / (double)MODEL_INPUT_W;
    _vertical_resize_scale = (double)_src_h / (double)MODEL_INPUT_H;

    /* Pre-compute the horizontal sampling offsets and weights. */
    for (_destination_x_index = 0; _destination_x_index < MODEL_INPUT_W; _destination_x_index++)
    {
        float _source_x_fraction = (float)(((double)_destination_x_index + 0.5)
                                          * _horizontal_resize_scale - 0.5);
        int   _source_x_index = (int)floorf(_source_x_fraction);

        _source_x_fraction -= (float)_source_x_index;

        if (0 > _source_x_index)
        {
            _source_x_index = 0;
            _source_x_fraction = 0.0f;
        }
        if (_source_x_index >= _src_w - 1)
        {
            _source_x_index = _src_w - 1;
            _source_x_fraction = 0.0f;
        }

        _horizontal_source_x_index_left[_destination_x_index] = _source_x_index;
        _horizontal_source_x_index_right[_destination_x_index] =
            (_source_x_index < _src_w - 1) ? (_source_x_index + 1) : (_src_w - 1);
        _horizontal_weight_right[_destination_x_index] =
            round_half_even_f(_source_x_fraction * (float)RESIZE_COEF_SCALE);
        _horizontal_weight_left[_destination_x_index] =
            round_half_even_f((1.0f - _source_x_fraction) * (float)RESIZE_COEF_SCALE);
    }

    for (_destination_y_index = 0; _destination_y_index < MODEL_INPUT_H; _destination_y_index++)
    {
        float  _source_y_fraction = (float)(((double)_destination_y_index + 0.5)
                                            * _vertical_resize_scale - 0.5);
        int    _source_y_index = (int)floorf(_source_y_fraction);
        int    _source_y_index_top;
        int    _source_y_index_bottom;
        int    _vertical_weight_top;
        int    _vertical_weight_bottom;
        size_t _source_row_top_offset;
        size_t _source_row_bottom_offset;

        _source_y_fraction -= (float)_source_y_index;

        if (0 > _source_y_index)
        {
            _source_y_index = 0;
            _source_y_fraction = 0.0f;
        }
        if (_source_y_index >= _src_h - 1)
        {
            _source_y_index = _src_h - 1;
            _source_y_fraction = 0.0f;
        }

        _source_y_index_top = _source_y_index;
        _source_y_index_bottom = (_source_y_index < _src_h - 1)
                               ? (_source_y_index + 1) : (_src_h - 1);
        _vertical_weight_bottom =
            round_half_even_f(_source_y_fraction * (float)RESIZE_COEF_SCALE);
        _vertical_weight_top =
            round_half_even_f((1.0f - _source_y_fraction) * (float)RESIZE_COEF_SCALE);

        _source_row_top_offset = (size_t)_source_y_index_top * (size_t)_src_w
                               * (size_t)MODEL_INPUT_CHANNELS;
        _source_row_bottom_offset = (size_t)_source_y_index_bottom * (size_t)_src_w
                                  * (size_t)MODEL_INPUT_CHANNELS;

        for (_destination_x_index = 0; _destination_x_index < MODEL_INPUT_W; _destination_x_index++)
        {
            int    _sample_x_index_left =
                _horizontal_source_x_index_left[_destination_x_index];
            int    _sample_x_index_right =
                _horizontal_source_x_index_right[_destination_x_index];
            int    _horizontal_weight_left_value =
                _horizontal_weight_left[_destination_x_index];
            int    _horizontal_weight_right_value =
                _horizontal_weight_right[_destination_x_index];
            size_t _source_channel_offset_left =
                (size_t)_sample_x_index_left * (size_t)MODEL_INPUT_CHANNELS;
            size_t _source_channel_offset_right =
                (size_t)_sample_x_index_right * (size_t)MODEL_INPUT_CHANNELS;
            size_t _destination_offset =
                ((size_t)_destination_y_index * (size_t)MODEL_INPUT_W
                 + (size_t)_destination_x_index) * (size_t)MODEL_INPUT_CHANNELS;

            for (_channel_index = 0; _channel_index < MODEL_INPUT_CHANNELS; _channel_index++)
            {
                int _top_left_pixel =
                    (int)p_src_rgb888[_source_row_top_offset + _source_channel_offset_left
                                       + (size_t)_channel_index];
                int _top_right_pixel =
                    (int)p_src_rgb888[_source_row_top_offset + _source_channel_offset_right
                                       + (size_t)_channel_index];
                int _bottom_left_pixel =
                    (int)p_src_rgb888[_source_row_bottom_offset + _source_channel_offset_left
                                       + (size_t)_channel_index];
                int _bottom_right_pixel =
                    (int)p_src_rgb888[_source_row_bottom_offset + _source_channel_offset_right
                                       + (size_t)_channel_index];

                /* Horizontal pass: each row scaled by 2^11. */
                int _top_horizontal_accumulator =
                    _top_left_pixel * _horizontal_weight_left_value
                    + _top_right_pixel * _horizontal_weight_right_value;
                int _bottom_horizontal_accumulator =
                    _bottom_left_pixel * _horizontal_weight_left_value
                    + _bottom_right_pixel * _horizontal_weight_right_value;

                /* Vertical pass: staged 11-bit fixed-point combine
                 * ((b*(h>>4))>>16), summed and rounded down by 2. */
                int _top_vertical_contribution =
                    ((_top_horizontal_accumulator >> 4) * _vertical_weight_top) >> 16;
                int _bottom_vertical_contribution =
                    ((_bottom_horizontal_accumulator >> 4) * _vertical_weight_bottom) >> 16;
                int _interpolated_pixel_value =
                    (_top_vertical_contribution + _bottom_vertical_contribution + 2) >> 2;

                if (0 > _interpolated_pixel_value)   { _interpolated_pixel_value = 0;   }
                if (255 < _interpolated_pixel_value) { _interpolated_pixel_value = 255; }

                p_dst_int8[_destination_offset + (size_t)_channel_index] =
                    quantize_channel_f32((float)_interpolated_pixel_value);
            }
        }
    }
}
