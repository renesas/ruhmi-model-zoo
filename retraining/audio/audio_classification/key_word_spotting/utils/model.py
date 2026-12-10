# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
#
# Portions derived from mlcommons/tiny (https://github.com/mlcommons/tiny),
# benchmark/training/keyword_spotting/keras_model.py (DS-CNN architecture),
# licensed under the Apache License, Version 2.0 (the upstream file carries no per-file copyright line).
# See LICENSE.md, Third-party notices.
"""DS-CNN architecture from the MLCommons Tiny KWS reference
(benchmark/training/keyword_spotting/keras_model.py:get_model('ds_cnn')).

Single source of truth for the model graph. train.py builds it here;
tflite_conversion.py loads saved .keras checkpoints, which already embed
this architecture together with the trained weights.
"""
from __future__ import annotations

import keras
from keras import layers, regularizers

from utils.audio_dataset import INPUT_SHAPE

MODEL_VARIANT: str = "ds_cnn"

DS_CNN_FILTERS: int = 64
DS_CNN_WEIGHT_DECAY: float = 1e-4
DS_CNN_DS_BLOCKS: int = 4


def build_ds_cnn(nc: int) -> keras.Model:
    """DS-CNN from keras_model.py:get_model('ds_cnn'), with an `nc`-way head."""
    reg = regularizers.l2(DS_CNN_WEIGHT_DECAY)
    inputs = keras.Input(shape=INPUT_SHAPE, name="input")
    x = layers.Conv2D(DS_CNN_FILTERS, (10, 4), strides=(2, 2), padding="same",
                      kernel_regularizer=reg)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.2)(x)
    for _ in range(DS_CNN_DS_BLOCKS):
        # Upstream passes kernel_regularizer here, which Keras 2 silently ignored for
        # DepthwiseConv2D (and Keras 3 rejects), so no L2 is applied, matching upstream.
        x = layers.DepthwiseConv2D((3, 3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(DS_CNN_FILTERS, (1, 1), padding="same", kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    x = layers.Dropout(0.4)(x)
    # The published kws_ref_model pools the whole 25x5 map (AvgPool ksize 25x5);
    # current upstream source computes (24, 5), which no longer matches it.
    x = layers.AveragePooling2D(pool_size=((INPUT_SHAPE[0] + 1) // 2, (INPUT_SHAPE[1] + 1) // 2))(x)
    x = layers.Flatten()(x)
    outputs = layers.Dense(nc, activation="softmax", name="classifier")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=MODEL_VARIANT)
