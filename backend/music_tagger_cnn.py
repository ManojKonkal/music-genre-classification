# -*- coding: utf-8 -*-
"""
MusicTaggerCNN – Fully updated for TensorFlow 2.x
"""

from __future__ import print_function, absolute_import

import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.layers import (
    Input, Dense, Dropout, Flatten, Conv2D,
    MaxPooling2D, BatchNormalization, ELU
)
from tensorflow.keras.models import Model


def MusicTaggerCNN(weights='msd', input_tensor=None, include_top=True):
    """
    Updated CNN model for music tagging (TF 2.x)
    """

    # Fixed input shape for mel-spectrogram
    input_shape = (96, 1366, 1)

    if input_tensor is None:
        mel_input = Input(shape=input_shape)
    else:
        mel_input = input_tensor

    # Input BN
    x = BatchNormalization(axis=1, name='bn_freq')(mel_input)

    # Conv Block 1
    x = Conv2D(64, (3, 3), padding='same', name='conv1')(x)
    x = BatchNormalization(axis=-1, name='bn1')(x)
    x = ELU()(x)
    x = MaxPooling2D(pool_size=(2, 4), name='pool1')(x)

    # Conv Block 2
    x = Conv2D(128, (3, 3), padding='same', name='conv2')(x)
    x = BatchNormalization(axis=-1, name='bn2')(x)
    x = ELU()(x)
    x = MaxPooling2D(pool_size=(2, 4), name='pool2')(x)

    # Conv Block 3
    x = Conv2D(128, (3, 3), padding='same', name='conv3')(x)
    x = BatchNormalization(axis=-1, name='bn3')(x)
    x = ELU()(x)
    x = MaxPooling2D(pool_size=(2, 4), name='pool3')(x)

    # Conv Block 4
    x = Conv2D(128, (3, 3), padding='same', name='conv4')(x)
    x = BatchNormalization(axis=-1, name='bn4')(x)
    x = ELU()(x)
    x = MaxPooling2D(pool_size=(3, 5), name='pool4')(x)

    # Conv Block 5
    x = Conv2D(64, (3, 3), padding='same', name='conv5')(x)
    x = BatchNormalization(axis=-1, name='bn5')(x)
    x = ELU()(x)
    x = MaxPooling2D(pool_size=(4, 4), name='pool5')(x)

    # Output
    x = Flatten()(x)
    if include_top:
        x = Dense(50, activation='sigmoid', name='output')(x)

    model = Model(inputs=mel_input, outputs=x, name="MusicTaggerCNN")

    return model
