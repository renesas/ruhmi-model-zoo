/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause AND MIT-CMU
 *
 * Portions derived from Pillow (https://github.com/python-pillow/Pillow) Resample.c (resampling coefficient
 * scheme), Copyright (c) 1997-2011 by Secret Labs AB, Copyright (c) 1995-2011 by Fredrik Lundh and contributors,
 * Copyright (c) 2010 by Jeffrey 'Alex' Clark and contributors, licensed under MIT-CMU.
 * See LICENSE.md, Third-party notices.
 */
/**********************************************************************************************************************
 * File Name    : preprocessing.c
 * Description  : EfficientViT-M0 (224x224 INT8) pre-processing: PIL-compatible bicubic resize (Catmull-Rom,
 *                half-pixel centres, anti-alias filter scaling), centre-crop to 224, ImageNet normalise, INT8
 *                quantise.
 *
 * The bicubic implementation mirrors PIL's ImagingResampleHorizontal /
 * Vertical (see libImaging/Resample.c) exactly:
 *   - scale       = src_size / target_size,
 *   - filterscale = max(scale, 1.0),
 *   - support     = 2.0 * filterscale,
 *   - source centre for output pixel i:  c = (i + 0.5) * scale,
 *   - kernel evaluated at  t = (x - c + 0.5) / filterscale,
 *   - weights normalised so they sum to 1.0, then quantised to 22-bit
 *     fixed-point (round half away from zero),
 *   - 32-bit integer accumulator with a 1 << 21 rounding bias, result
 *     shifted down by 22 bits and clamped to [0, 255] before cropping.
 *
 * Using the same double-precision coefficients and fixed-point
 * accumulation as PIL makes the resized uint8 buffer bit-identical to
 * the host pipeline for the downscaling case seen on device.
 *********************************************************************************************************************/

/**********************************************************************************************************************
 * Includes
 *********************************************************************************************************************/
#include <math.h>
#include <stddef.h>
#include <string.h>

#include "preprocessing.h"
#include "model_metadata.h"

/**********************************************************************************************************************
 * Macro definitions
 *********************************************************************************************************************/

/* MAX_SRC_DIM is the largest native-resolution height/width supported in the horizontal-pass intermediate buffer. */
#define MAX_SRC_DIM               (1024)
#define MAX_KSIZE                 (33)

/* PIL's fixed-point coefficient precision (libImaging/Resample.c). */
#define PRECISION_BITS            (32 - 8 - 2)   /* 22 */

/**********************************************************************************************************************
 * Typedefs
 *********************************************************************************************************************/

/* Per-output-pixel resample coefficient table entry. For each output pixel we keep a starting source-pixel index and
 * up to MAX_KSIZE fixed-point weights. */
typedef struct
{
    int32_t _xmin;
    int32_t _ksize;
    int32_t weights[MAX_KSIZE];
} ResampleCoeffs_t;

/**********************************************************************************************************************
 * Private global variables
 *********************************************************************************************************************/

/* Scratch buffer. The horizontal pass writes (src_h x RESIZE_SIZE x 3) uint8 pixels. The fused vertical pass reads
 * it and writes the INT8 model input tensor directly, so no intermediate resized image is stored. The buffer is
 * placed in the on-chip SRAM .ram_noinit section (not initialised at start-up) for faster access than SDRAM. */
static uint8_t s_horiz_pass_buf[MAX_SRC_DIM * RESIZE_SIZE * MODEL_INPUT_CHANNELS]
    __attribute__((aligned(16), section(".ram_noinit")));

/* Coefficient table sized for the larger of the horizontal-pass output (RESIZE_SIZE) and vertical-pass output
 * (RESIZE_SIZE). Placed in the on-chip SRAM .ram_noinit section (fully rewritten by precompute_coeffs() before each
 * use, so no start-up initialisation is needed), 16-byte aligned. */
static ResampleCoeffs_t s_coeffs[RESIZE_SIZE]
    __attribute__((aligned(16), section(".ram_noinit")));

/**********************************************************************************************************************
 * Private function prototypes
 *********************************************************************************************************************/
static double  bicubic_kernel(double x_val);
static void    precompute_coeffs(int32_t in_size, int32_t out_size, ResampleCoeffs_t *p_coeffs);
static uint8_t clip8_fixed(int32_t accum);
static void    horiz_pass(const uint8_t *p_src, int32_t src_w, int32_t src_h, int32_t dst_w, uint8_t *p_dst);
static int8_t  quantize_channel(float pixel_norm);
static void    vert_pass_crop_normalize_quantize(const uint8_t *p_src, int32_t src_h, int8_t *p_dst_int8);

/**********************************************************************************************************************
 * Private functions
 *********************************************************************************************************************/

/*******************************************************************************************************************//**
 * @brief Bicubic (Catmull-Rom, a = -0.5) resampling kernel.
 *
 * @param[in]  x_val   Distance from the kernel centre, in units of the (filter-scaled) source pixel.
 *
 * @retval     Kernel weight at x_val; 0.0 for |x_val| >= 2.
 **********************************************************************************************************************/
static double bicubic_kernel(double x_val)
{
    const double _coef_a = -0.5;
    double       _abs_x;
    double       _weight;

    _abs_x = (x_val < 0.0) ? -x_val : x_val;

    if (_abs_x < 1.0)
    {
        _weight = ((_coef_a + 2.0) * _abs_x - (_coef_a + 3.0)) * _abs_x * _abs_x + 1.0;
    }
    else if (_abs_x < 2.0)
    {
        _weight = (((_abs_x - 5.0) * _abs_x + 8.0) * _abs_x - 4.0) * _coef_a;
    }
    else
    {
        _weight = 0.0;
    }

    return _weight;
}

/*******************************************************************************************************************//**
 * @brief Precompute per-axis resample coefficients (PIL-compatible, 22-bit fixed-point weights).
 *
 * @param[in]  in_size    Source size along the resampled axis, in pixels.
 * @param[in]  out_size   Destination size along the resampled axis, in pixels (<= RESIZE_SIZE).
 * @param[out] p_coeffs   Coefficient table, one entry per output pixel.
 *
 * @retval     None.
 **********************************************************************************************************************/
static void precompute_coeffs(int32_t          in_size,
                              int32_t          out_size,
                              ResampleCoeffs_t *p_coeffs)
{
    double  _scale;
    double  _filter_scale;
    double  _support;
    double  _center;
    double  _inv_filter_scale;
    double  _kernel[MAX_KSIZE];
    double  _sum_w;
    double  _tap_weight;
    double  _scaled_weight;
    int32_t _out_idx;
    int32_t _tap_idx;
    int32_t _src_min;
    int32_t _src_max;

    _scale        = (double)in_size / (double)out_size;
    _filter_scale = (_scale < 1.0) ? 1.0 : _scale;
    _support      = 2.0 * _filter_scale;

    for (_out_idx = 0; _out_idx < out_size; _out_idx++)
    {
        _center           = ((double)_out_idx + 0.5) * _scale;
        _inv_filter_scale = 1.0 / _filter_scale;

        /* Source window [_src_min, _src_min + _src_max) covered by the kernel, clamped to the image and to
         * MAX_KSIZE taps. */
        _src_min = (int32_t)(_center - _support + 0.5);
        if (_src_min < 0)
        {
            _src_min = 0;
        }
        else
        {
            /* Window start is already inside the image. */
        }

        _src_max = (int32_t)(_center + _support + 0.5);
        if (_src_max > in_size)
        {
            _src_max = in_size;
        }
        else
        {
            /* Window end is already inside the image. */
        }

        _src_max -= _src_min;
        if (_src_max > MAX_KSIZE)
        {
            _src_max = MAX_KSIZE;
        }
        else
        {
            /* Tap count fits the coefficient table. */
        }

        /* Evaluate the kernel for every tap and accumulate the weight sum. */
        _sum_w = 0.0;
        for (_tap_idx = 0; _tap_idx < _src_max; _tap_idx++)
        {
            _tap_weight = bicubic_kernel(((double)(_tap_idx + _src_min) - _center + 0.5) * _inv_filter_scale);
            _kernel[_tap_idx] = _tap_weight;
            _sum_w           += _tap_weight;
        }

        /* Normalise the weights so they sum to 1.0. */
        for (_tap_idx = 0; _tap_idx < _src_max; _tap_idx++)
        {
            if (0.0 != _sum_w)
            {
                _kernel[_tap_idx] /= _sum_w;
            }
            else
            {
                /* Zero sum: leave the weights unnormalised. */
            }
        }

        /* Quantize to PIL's 22-bit fixed-point weights, rounding half away from zero (matches
         * normalize_coeffs_8bpc). */
        for (_tap_idx = 0; _tap_idx < _src_max; _tap_idx++)
        {
            _scaled_weight = _kernel[_tap_idx] * (double)(1 << PRECISION_BITS);
            p_coeffs[_out_idx].weights[_tap_idx] =
                (int32_t)((_scaled_weight < 0.0) ? (_scaled_weight - 0.5) : (_scaled_weight + 0.5));
        }
        p_coeffs[_out_idx]._xmin  = _src_min;
        p_coeffs[_out_idx]._ksize = _src_max;
    }
}

/*******************************************************************************************************************//**
 * @brief Fixed-point accumulator to uint8, matching PIL's clip8().
 *
 * @param[in]  accum   Fixed-point accumulator with PRECISION_BITS fractional bits.
 *
 * @retval     Accumulator shifted down by PRECISION_BITS and clamped to [0, 255].
 **********************************************************************************************************************/
static uint8_t clip8_fixed(int32_t accum)
{
    uint8_t _pixel;

    if (accum >= (1 << PRECISION_BITS << 8))
    {
        _pixel = 255U;
    }
    else if (accum <= 0)
    {
        _pixel = 0U;
    }
    else
    {
        _pixel = (uint8_t)(accum >> PRECISION_BITS);
    }

    return _pixel;
}

/*******************************************************************************************************************//**
 * @brief Horizontal resample pass: (src_h x src_w) -> (src_h x dst_w), RGB interleaved.
 *
 * @param[in]  p_src   Source buffer, HWC layout, src_h x src_w x MODEL_INPUT_CHANNELS uint8.
 * @param[in]  src_w   Source width in pixels.
 * @param[in]  src_h   Source height in pixels.
 * @param[in]  dst_w   Destination width in pixels (<= RESIZE_SIZE).
 * @param[out] p_dst   Destination buffer, src_h x dst_w x MODEL_INPUT_CHANNELS uint8.
 *
 * @retval     None.
 **********************************************************************************************************************/
static void horiz_pass(const uint8_t *p_src,
                       int32_t        src_w,
                       int32_t        src_h,
                       int32_t        dst_w,
                       uint8_t       *p_dst)
{
    const ResampleCoeffs_t *p_coeff;
    const uint8_t          *p_src_row;
    uint8_t                *p_dst_row;
    int32_t                 _row_idx;
    int32_t                 _col_idx;
    int32_t                 _chan_idx;
    int32_t                 _tap_idx;
    int32_t                 _accum;

    /* Weights depend only on the sizes, so compute them once for the whole pass. */
    precompute_coeffs(src_w, dst_w, s_coeffs);

    for (_row_idx = 0; _row_idx < src_h; _row_idx++)
    {
        p_src_row = p_src + (size_t)_row_idx * (size_t)src_w * (size_t)MODEL_INPUT_CHANNELS;
        p_dst_row = p_dst + (size_t)_row_idx * (size_t)dst_w * (size_t)MODEL_INPUT_CHANNELS;

        for (_col_idx = 0; _col_idx < dst_w; _col_idx++)
        {
            p_coeff = &s_coeffs[_col_idx];

            for (_chan_idx = 0; _chan_idx < MODEL_INPUT_CHANNELS; _chan_idx++)
            {
                /* Start from the rounding bias, then accumulate weighted source pixels. */
                _accum = 1 << (PRECISION_BITS - 1);
                for (_tap_idx = 0; _tap_idx < p_coeff->_ksize; _tap_idx++)
                {
                    _accum += (int32_t)p_src_row[(size_t)(p_coeff->_xmin + _tap_idx) * MODEL_INPUT_CHANNELS
                                                 + _chan_idx]
                              * p_coeff->weights[_tap_idx];
                }
                p_dst_row[(size_t)_col_idx * MODEL_INPUT_CHANNELS + _chan_idx] = clip8_fixed(_accum);
            }
        }
    }
}

/*******************************************************************************************************************//**
 * @brief Quantize one normalised channel value to INT8:
 *
 *          q = round(f / MODEL_INPUT_SCALE + MODEL_INPUT_ZERO_POINT);  q = clip(q, -128, 127)
 *
 * @param[in]  pixel_norm   Normalised channel value, (pixel / 255 - mean) / std.
 *
 * @retval     Quantized value, saturated to the int8 range.
 **********************************************************************************************************************/
static int8_t quantize_channel(float pixel_norm)
{
    int32_t _quant_val;

    _quant_val = (int32_t)nearbyintf(pixel_norm / MODEL_INPUT_SCALE + (float)MODEL_INPUT_ZERO_POINT);

    /* Saturate to the int8 range. */
    if (_quant_val < -128)
    {
        _quant_val = -128;
    }
    else if (_quant_val > 127)
    {
        _quant_val = 127;
    }
    else
    {
        /* Value already inside the int8 range. */
    }

    return (int8_t)_quant_val;
}

/*******************************************************************************************************************//**
 * @brief Fused vertical resample, centre-crop, ImageNet normalisation and INT8 quantisation. Only the output rows and
 * columns inside the crop window are computed, and results are written straight into the model input tensor:
 *
 *          p = clip8(vertical bicubic);  f = p / 255.0;  f = (f - mean[c]) / std[c];  q = quantize_channel(f)
 *
 * @param[in]  p_src        Horizontal-pass output, HWC layout, src_h x RESIZE_SIZE x MODEL_INPUT_CHANNELS uint8.
 * @param[in]  src_h        Source height in pixels (rows in p_src).
 * @param[out] p_dst_int8   Model input tensor, MODEL_INPUT_ELEMENTS int8.
 *
 * @retval     None.
 **********************************************************************************************************************/
static void vert_pass_crop_normalize_quantize(const uint8_t *p_src,
                                              int32_t        src_h,
                                              int8_t        *p_dst_int8)
{
    static const float s_mean[MODEL_INPUT_CHANNELS] = {
        IMAGENET_MEAN_R, IMAGENET_MEAN_G, IMAGENET_MEAN_B
    };
    static const float s_std[MODEL_INPUT_CHANNELS] = {
        IMAGENET_STD_R, IMAGENET_STD_G, IMAGENET_STD_B
    };

    const ResampleCoeffs_t *p_coeff;
    const uint8_t          *p_src_row;
    int8_t                 *p_dst_row;
    int32_t                 _row_idx;
    int32_t                 _col_idx;
    int32_t                 _chan_idx;
    int32_t                 _tap_idx;
    int32_t                 _accum;
    size_t                  _src_col;
    float                   _value;

    /* Weights depend only on the sizes, so compute them once for the whole pass. */
    precompute_coeffs(src_h, RESIZE_SIZE, s_coeffs);

    for (_row_idx = 0; _row_idx < MODEL_INPUT_H; _row_idx++)
    {
        /* Coefficients for the resized row inside the crop window; destination row in the model input tensor. */
        p_coeff   = &s_coeffs[_row_idx + CROP_TOP];
        p_dst_row = p_dst_int8
            + (size_t)_row_idx * (size_t)MODEL_INPUT_W * (size_t)MODEL_INPUT_CHANNELS;

        for (_col_idx = 0; _col_idx < MODEL_INPUT_W; _col_idx++)
        {
            /* Column in the horizontal-pass buffer (stride RESIZE_SIZE) after applying the crop offset. */
            _src_col = (size_t)(_col_idx + CROP_LEFT);

            for (_chan_idx = 0; _chan_idx < MODEL_INPUT_CHANNELS; _chan_idx++)
            {
                /* Start from the rounding bias, then accumulate weighted source rows. */
                _accum = 1 << (PRECISION_BITS - 1);
                for (_tap_idx = 0; _tap_idx < p_coeff->_ksize; _tap_idx++)
                {
                    p_src_row = p_src
                        + (size_t)(p_coeff->_xmin + _tap_idx) * (size_t)RESIZE_SIZE * (size_t)MODEL_INPUT_CHANNELS;
                    _accum += (int32_t)p_src_row[_src_col * MODEL_INPUT_CHANNELS + (size_t)_chan_idx]
                              * p_coeff->weights[_tap_idx];
                }

                _value = (float)clip8_fixed(_accum) / 255.0f;
                _value = (_value - s_mean[_chan_idx]) / s_std[_chan_idx];
                p_dst_row[(size_t)_col_idx * MODEL_INPUT_CHANNELS + (size_t)_chan_idx] = quantize_channel(_value);
            }
        }
    }
}

/**********************************************************************************************************************
 * Exported functions
 *********************************************************************************************************************/

/*******************************************************************************************************************//**
 * @brief Pre-processing entry point. Bicubic-resizes the source image to RESIZE_SIZE x RESIZE_SIZE, centre-crops to
 * MODEL_INPUT_H x MODEL_INPUT_W, applies ImageNet normalisation and INT8 quantises into the model input tensor.
 *
 * @param[in]  p_src_rgb888   Source RGB buffer, HWC layout, src_h x src_w x 3 uint8. Must not be NULL.
 * @param[in]  src_w          Source image width in pixels (>= 1).
 * @param[in]  src_h          Source image height in pixels (>= 1 and <= MAX_SRC_DIM).
 * @param[out] p_dst_int8     Destination int8 buffer, size >= MODEL_INPUT_ELEMENTS. Must not be NULL.
 *
 * @retval     None. The function returns without writing if a pointer is NULL or a dimension is invalid.
 **********************************************************************************************************************/
void preprocess(const uint8_t *p_src_rgb888,
                int32_t        src_w,
                int32_t        src_h,
                int8_t        *p_dst_int8)
{
    /* Reject invalid buffers or dimensions; nothing is written in this case. */
    if ((NULL == p_src_rgb888) || (NULL == p_dst_int8)
        || (src_w <= 0) || (src_h <= 0)
        || (src_h > MAX_SRC_DIM))
    {
        return;
    }
    else
    {
        /* Inputs are valid; continue. */
    }

    /* Two-pass separable bicubic, with the vertical pass fused with crop, normalise and quantise:
     *   src (src_h x src_w) -> horiz -> (src_h x RESIZE_SIZE) -> vert + crop + normalise + quantise
     *   -> model input tensor (MODEL_INPUT_H x MODEL_INPUT_W). */
    horiz_pass(p_src_rgb888, src_w, src_h, RESIZE_SIZE, s_horiz_pass_buf);
    vert_pass_crop_normalize_quantize(s_horiz_pass_buf, src_h, p_dst_int8);
}
