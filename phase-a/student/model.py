"""Compact TensorFlow 1D CNN for six-class UCI HAR activity classification."""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def build_activity_model(input_samples: int = 100, input_channels: int = 12, num_classes: int = 6) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(input_samples, input_channels), name="sensor_window")
    x = tf.keras.layers.Conv1D(16, 5, padding="same", activation="relu", name="conv1")(inputs)
    x = tf.keras.layers.Conv1D(32, 5, padding="same", activation="relu", name="conv2")(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2, name="pool")(x)
    x = tf.keras.layers.Conv1D(32, 3, padding="same", activation="relu", name="conv3")(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name="global_average_pool")(x)
    x = tf.keras.layers.Dense(16, activation="relu", name="dense")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="activity_class")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="tiny_1d_cnn_activity_classifier")


def model_resource_report(model: tf.keras.Model, input_samples: int = 100, input_channels: int = 12) -> dict:
    """Compute parameter, MAC, activation-tensor, and serialized model sizes.

    Activation values are a static FP32 estimate: `activation_bytes_upper_bound`
    sums layer outputs (no allocator reuse); `largest_single_activation_bytes`
    reports the largest individual layer output. MACs count Conv1D and Dense
    multiply-accumulates only; pooling, activation and softmax operations are
    excluded.
    """
    macs = 0
    layer_outputs = []
    for layer in model.layers:
        shape = layer.output.shape
        dims = [int(dim) for dim in shape[1:] if dim is not None]
        if dims:
            layer_outputs.append(int(np.prod(dims)))
        if isinstance(layer, tf.keras.layers.Conv1D):
            output_steps = int(shape[1])
            macs += output_steps * layer.kernel_size[0] * layer.input.shape[-1] * layer.filters
        elif isinstance(layer, tf.keras.layers.Dense):
            macs += int(layer.input.shape[-1]) * layer.units

    parameter_count = int(model.count_params())
    return {
        "parameter_count": parameter_count,
        "macs_per_window": int(macs),
        "fp32_weights_bytes": parameter_count * 4,
        "activation_memory_method": "static FP32 layer-output accounting; sum is an upper bound without buffer reuse",
        "activation_bytes_upper_bound": int(sum(layer_outputs) * 4),
        "largest_single_activation_bytes": int(max(layer_outputs, default=input_samples * input_channels) * 4),
        "input_shape": [input_samples, input_channels],
        "deployment_size_bytes": None,
        "deployment_size_note": "Set to the actual saved .keras file size after serialization; includes model metadata.",
    }
