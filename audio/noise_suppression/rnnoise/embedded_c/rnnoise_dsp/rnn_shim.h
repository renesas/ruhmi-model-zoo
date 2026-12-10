/*
 * Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
 *
 * SPDX-License-Identifier: BSD-3-Clause AND BSD-3-Clause
 *
 * Portions derived from xiph/rnnoise (https://github.com/xiph/rnnoise),
 * Copyright (c) 2007-2017, 2024 Jean-Marc Valin, Copyright (c) 2023 Amazon,
 * Copyright (c) 2017, Mozilla, Copyright (c) 2005-2017, Xiph.Org Foundation,
 * Copyright (c) 2003-2004, Mark Borgerding, licensed under BSD-3-Clause.
 * See LICENSE.md, Third-party notices.
 */
/**
 * @file rnn_shim.h
 * @brief Shim header replacing upstream rnn.h/rnn_data.c with the TFLM INT8 back-end.
 * @details
 *   Upstream rnnoise's denoise.c reaches into its own NN runtime
 *   (rnn.c / rnn.h / rnn_data.c) via three symbols:
 *
 *     - struct RNNState          per-stream GRU INT8 activations
 *     - struct RNNModel          read-only layer-size metadata
 *     - rnnoise_model_orig       default model instance
 * 
 *   both are replaced by compute_rnn_int8(), which calls RunModel().
 *
 *   This header re-declares RNNState / RNNModel so denoise.c compiles
 *   with the TFLM back-end.
 *
 *   rnnoise_model_orig and compute_rnn_int8() are defined in
 *   embedded_c/rnn_tflm.c (reference glue on top of the generated model.h).
 *
 *   Nothing outside rnnoise_dsp/ should include this header — it is the
 *   private cut-over point between the vendored DSP and the TFLM NN back-end.
 */

#ifndef RNN_SHIM_H_
#define RNN_SHIM_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Read-only NN layer-size descriptor for the RNNoise GRU model.
 * @details Upstream's RNNModel carries weight/bias pointers; on this port
 *          only the three hidden-unit counts are kept. The TFLM model
 *          fixes all shapes at conversion time.
 */
typedef struct RNNModel {
    int vad_gru_size;       /**< @brief VAD GRU hidden units (24).    */
    int noise_gru_size;     /**< @brief Noise GRU hidden units (48).  */
    int denoise_gru_size;   /**< @brief Denoise GRU hidden units (96).*/
} RNNModel;

typedef RNNModel rnn_model_t;

/**
 * @brief Per-stream GRU hidden-state activations (INT8).
 * @details Upstream's RNNState uses float buffers; this port stores the
 *          three GRU states in INT8 (the native TFLM model I/O
 *          type) so DenoiseState layout is bit-identical to upstream.
 *          Buffer sizes are fixed by the model (see model_metadata.h §3).
 */
typedef struct RNNState {
    const RNNModel *model;                      /**< @brief Pointer to the model descriptor.      */
    int8_t vad_gru_state    [24];               /**< @brief VAD GRU hidden state    (INT8, 24 B). */
    int8_t noise_gru_state  [48];               /**< @brief Noise GRU hidden state  (INT8, 48 B). */
    int8_t denoise_gru_state[96];               /**< @brief Denoise GRU hidden state(INT8, 96 B). */
} RNNState;

typedef RNNState rnn_state_t;

/* ---- Built-in model — defined in embedded_c/rnn_tflm.c ------------
 * Upstream ships a single global `rnnoise_model_orig` inside
 * `rnn_data.c`. We don't take rnn_data.c; the definition lives in
 * `rnn_tflm.c` instead. */
extern const RNNModel rnnoise_model_orig;

/* ---- NN inference entry point — defined in embedded_c/rnn_tflm.c ---
 * compute_rnn_int8() performs the INT8 NPU inference: copies quantised
 * inputs into model tensors, calls RunModel(), copies next-state outputs
 * back into rnn->*_gru_state, and returns raw INT8 gains/vad_prob.
 * denoise.c quantises features before calling and dequantises afterwards. */
void compute_rnn_int8(RNNState     *rnn,
                      int8_t       *p_gains_int8_out,
                      int8_t       *p_vad_prob_int8_out,
                      const int8_t *p_main_input_int8);

#ifdef __cplusplus
}
#endif

#endif /* RNN_SHIM_H_ */
