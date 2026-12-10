/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**********************************************************************************************************************
 * File Name    : postprocessing.c
 * Description  : DeepLabV3 (257x257 INT8) post-processing:
 *                  1. fused 33->257 bilinear upsampling + per-pixel argmax over the 21 class logits;
 *                  2. dominant non-background class summary;
 *                  3. postprocess() entry point that runs (1) then (2).
 *********************************************************************************************************************/

/**********************************************************************************************************************
 * Includes
 *********************************************************************************************************************/
#include <string.h>

#include "postprocessing.h"
#include "model_metadata.h"

/*******************************************************************************************************************//**
 * @brief Fused align_corners bilinear upsampling (33x33 -> 257x257, factor 8) and per-pixel argmax over the 21 class
 * logits, without materialising the 257x257x21 logit tensor.
 *
 * All classes share one quantisation scale/zero-point, so argmax is taken directly on integer interpolation sums:
 * a vertical pass (weights 8-fy, fy) into a 33x21 int16 row buffer, then a horizontal pass (weights 8-fx, fx)
 * evaluated for the 8 pixels of a source cell together; the total weight is 64 for every pixel. On ties the lowest
 * class index wins.
 *
 * @param[in]  p_output_int8   Model output, HWC layout, MODEL_LOGITS_H x MODEL_LOGITS_W x MODEL_OUTPUT_CLASSES.
 * @param[out] p_segmap_u8     Per-pixel class index buffer, size >= MODEL_SEGMAP_ELEMENTS uint8.
 *
 * @retval     None. The function returns without writing if any pointer is NULL.
 **********************************************************************************************************************/
void compute_segmentation_map(const int8_t *p_output_int8,
                              uint8_t      *p_segmap_u8)
{
    int16_t        _rows[MODEL_LOGITS_W * MODEL_OUTPUT_CLASSES];
    const int32_t  _f = MODEL_UPSAMPLE_FACTOR;
    const size_t   _row_stride = (size_t)MODEL_LOGITS_W * (size_t)MODEL_OUTPUT_CLASSES;
    int32_t        _y;
    int32_t        _x;
    int32_t        _c;

    /* Reject invalid buffers; nothing is written in this case. */
    if ((NULL == p_output_int8) || (NULL == p_segmap_u8))
    {
        return;
    }

    for (_y = 0; _y < MODEL_OUTPUT_H; _y++)
    {
        int32_t       _y0 = _y / _f;
        int32_t       _fy;
        const int8_t *p_top;
        const int8_t *p_bot;
        size_t        _i;

        if (_y0 > (MODEL_LOGITS_H - 2))
        {
            _y0 = MODEL_LOGITS_H - 2;
        }
        _fy   = _y - (_y0 * _f);
        p_top = &p_output_int8[(size_t)_y0 * _row_stride];
        p_bot = p_top + _row_stride;

        /* Vertical interpolation of one source row pair (weight sum 8). */
        for (_i = 0; _i < _row_stride; _i++)
        {
            _rows[_i] = (int16_t)(((int32_t)p_top[_i] * (_f - _fy)) + ((int32_t)p_bot[_i] * _fy));
        }

        /* Horizontal interpolation fused with the argmax, 8 output pixels per source cell at a time:
         * v(fx) = 8*L + fx*(R - L) for fx = 0..7 (total weight 64), an int16x8 shape that the compiler maps onto
         * Helium; |v| <= 64*128 fits int16. Strict '>' keeps ties at the lowest class index. */
        for (_x = 0; _x < (MODEL_LOGITS_W - 1); _x++)
        {
            const int16_t *p_l = &_rows[(size_t)_x * (size_t)MODEL_OUTPUT_CLASSES];
            const int16_t *p_r = p_l + MODEL_OUTPUT_CLASSES;
            int16_t        _best[MODEL_UPSAMPLE_FACTOR];
            uint8_t        _best_class[MODEL_UPSAMPLE_FACTOR];
            uint8_t       *p_dst = &p_segmap_u8[((size_t)_y * (size_t)MODEL_OUTPUT_W) + ((size_t)_x * (size_t)_f)];
            int32_t        _k;

            for (_k = 0; _k < _f; _k++)
            {
                _best[_k]       = (int16_t)((p_l[0] * _f) + ((p_r[0] - p_l[0]) * _k));
                _best_class[_k] = 0U;
            }
            for (_c = 1; _c < MODEL_OUTPUT_CLASSES; _c++)
            {
                const int16_t _base = (int16_t)(p_l[_c] * _f);
                const int16_t _diff = (int16_t)(p_r[_c] - p_l[_c]);
                for (_k = 0; _k < _f; _k++)
                {
                    const int16_t _v = (int16_t)(_base + (_diff * _k));
                    if (_v > _best[_k])
                    {
                        _best[_k]       = _v;
                        _best_class[_k] = (uint8_t)_c;
                    }
                }
            }
            for (_k = 0; _k < _f; _k++)
            {
                p_dst[_k] = _best_class[_k];
            }
        }

        /* Last column (x = 256) coincides with source column 32. */
        {
            const int16_t *p_r = &_rows[(size_t)(MODEL_LOGITS_W - 1) * (size_t)MODEL_OUTPUT_CLASSES];
            int16_t        _best_v = p_r[0];
            uint8_t        _best_c = 0U;
            for (_c = 1; _c < MODEL_OUTPUT_CLASSES; _c++)
            {
                if (p_r[_c] > _best_v)
                {
                    _best_v = p_r[_c];
                    _best_c = (uint8_t)_c;
                }
            }
            p_segmap_u8[((size_t)_y * (size_t)MODEL_OUTPUT_W) + (size_t)(MODEL_OUTPUT_W - 1)] = _best_c;
        }
    }
}

/*******************************************************************************************************************//**
 * @brief Dominant non-background class summary. Counts each class in the segmentation map and returns the most
 * frequent non-background class. If only background pixels are present, returns class VOC_BACKGROUND_CLASS_ID with
 * a count of 0.
 *
 * @param[in]  p_segmap_u8         Per-pixel class map produced by compute_segmentation_map().
 * @param[out] p_dominant_class    Dominant non-background class index (or VOC_BACKGROUND_CLASS_ID if none).
 * @param[out] p_dominant_pixels   Pixel count for the dominant class (or 0 if only background is present).
 *
 * @retval     None. The function returns without writing if any pointer is NULL.
 **********************************************************************************************************************/
void find_dominant_class(const uint8_t *p_segmap_u8,
                         int           *p_dominant_class,
                         uint32_t      *p_dominant_pixels)
{
    uint32_t _class_counts[VOC_NUM_CLASSES];
    uint32_t _non_background_total;
    uint32_t _best_count;
    int      _best_class;
    size_t   _pixel_idx;
    size_t   _class_idx;
    uint8_t  _label;

    /* Reject invalid buffers; nothing is written in this case. */
    if ((NULL == p_segmap_u8) || (NULL == p_dominant_class) || (NULL == p_dominant_pixels))
    {
        return;
    }

    (void)memset(_class_counts, 0, sizeof(_class_counts));

    /* Build a histogram of class labels over the whole segmentation map. */
    for (_pixel_idx = 0; _pixel_idx < (size_t)MODEL_SEGMAP_ELEMENTS; _pixel_idx++)
    {
        _label = p_segmap_u8[_pixel_idx];
        if ((uint32_t)_label < (uint32_t)VOC_NUM_CLASSES)
        {
            _class_counts[_label]++;
        }
        else
        {
            /* Out-of-range label: ignore it so the histogram is never indexed out of bounds. */
        }
    }

    /* Total number of pixels that are not background (class 0 is skipped). */
    _non_background_total = 0U;
    for (_class_idx = 1; _class_idx < (size_t)VOC_NUM_CLASSES; _class_idx++)
    {
        _non_background_total += _class_counts[_class_idx];
    }

    /* Only background present: report background with a zero pixel count. */
    if (0U == _non_background_total)
    {
        *p_dominant_class  = VOC_BACKGROUND_CLASS_ID;
        *p_dominant_pixels = 0U;
        return;
    }

    /* Seed the search with the first non-background class, then scan the rest. */
    _best_class = VOC_BACKGROUND_CLASS_ID + 1;
    _best_count = _class_counts[VOC_BACKGROUND_CLASS_ID + 1];
    for (_class_idx = (size_t)(VOC_BACKGROUND_CLASS_ID + 2); _class_idx < (size_t)VOC_NUM_CLASSES; _class_idx++)
    {
        /* Strict '>' keeps ties at the lowest class index. */
        if (_class_counts[_class_idx] > _best_count)
        {
            _best_count = _class_counts[_class_idx];
            _best_class = (int)_class_idx;
        }
        else
        {
            /* Current winner is unchanged. */
        }
    }

    *p_dominant_class  = _best_class;
    *p_dominant_pixels = _best_count;
}

/*******************************************************************************************************************//**
 * @brief Post-processing entry point. Runs compute_segmentation_map() followed by find_dominant_class() in one call.
 *
 * @param[in]  p_output_int8       Model output, HWC layout, MODEL_LOGITS_H x MODEL_LOGITS_W x MODEL_OUTPUT_CLASSES.
 * @param[out] p_segmap_u8         Per-pixel class index buffer, size >= MODEL_SEGMAP_ELEMENTS uint8.
 * @param[out] p_dominant_class    Dominant non-background class index (or VOC_BACKGROUND_CLASS_ID if none).
 * @param[out] p_dominant_pixels   Pixel count for the dominant class (or 0 if only background is present).
 *
 * @retval     None. The function returns without writing if any pointer is NULL.
 **********************************************************************************************************************/
void postprocess(const int8_t *p_output_int8,
                 uint8_t      *p_segmap_u8,
                 int          *p_dominant_class,
                 uint32_t     *p_dominant_pixels)
{
    /* Reject invalid buffers; nothing is written in this case. */
    if ((NULL == p_output_int8) || (NULL == p_segmap_u8) ||
        (NULL == p_dominant_class) || (NULL == p_dominant_pixels))
    {
        return;
    }

    /* Step 1: per-pixel argmax; Step 2: dominant non-background class from that map. */
    compute_segmentation_map(p_output_int8, p_segmap_u8);
    find_dominant_class(p_segmap_u8, p_dominant_class, p_dominant_pixels);
}

