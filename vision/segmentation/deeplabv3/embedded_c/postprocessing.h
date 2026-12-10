/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**********************************************************************************************************************
 * File Name    : postprocessing.h
 * Description  : DeepLabV3 (257x257 INT8) post-processing APIs.
 *
 * postprocess() consumes the model's INT8 output tensor and produces:
 *   - a per-pixel class-index segmentation map, and
 *   - the dominant non-background class summary (class id + pixel count).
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
                 uint32_t     *p_dominant_pixels);

#ifdef __cplusplus
}
#endif

#endif /* POSTPROCESSING_H */

