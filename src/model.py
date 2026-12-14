"""MobileNetV2 transfer-learning model definition (Keras).

Graph:  RGB image in [0,255] -> Rescaling to [-1,1] -> MobileNetV2 (ImageNet, no top)
        -> GlobalAveragePooling2D -> Dropout -> Dense(softmax)

Because the head is GAP -> Dense, Grad-CAM for class c reduces exactly to
    ReLU( sum_k w[k, c] * A_k )        (A = last conv feature maps, w = Dense kernel)
which lets the Raspberry Pi compute Grad-CAM from a two-output TFLite model
(probabilities + feature maps) without TensorFlow. See src/explainability.py.
"""
from __future__ import annotations

import keras
from keras import layers

PREPROCESS_LAYER = "mobilenet_preprocess"
GAP_LAYER = "gap"
CLASSIFIER_LAYER = "classifier"


def build_model(num_classes: int, image_size: int = 224, dropout: float = 0.3, alpha: float = 1.0,
                weights: str | None = "imagenet") -> keras.Model:
    inputs = keras.Input((image_size, image_size, 3), name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name=PREPROCESS_LAYER)(inputs)
    base = keras.applications.MobileNetV2(input_shape=(image_size, image_size, 3), include_top=False,
                                          weights=weights, alpha=alpha)
    base.trainable = False
    features = base(x, training=False)  # BatchNorm stays in inference mode, also while fine-tuning
    x = layers.GlobalAveragePooling2D(name=GAP_LAYER)(features)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name=CLASSIFIER_LAYER)(x)
    return keras.Model(inputs, outputs, name="mango_leaf_mobilenetv2")


def get_base(model: keras.Model) -> keras.Model:
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("Backbone sub-model not found in the classification model.")


def set_finetune(model: keras.Model, from_layer: int) -> int:
    """Unfreeze backbone layers >= from_layer (BatchNorm layers stay frozen). Returns #trainable layers."""
    base = get_base(model)
    base.trainable = True
    n = 0
    for i, layer in enumerate(base.layers):
        trainable = i >= from_layer and not isinstance(layer, layers.BatchNormalization)
        layer.trainable = trainable
        n += int(trainable)
    return n


def export_model(model: keras.Model) -> keras.Model:
    """Inference graph with two outputs: [probabilities, last conv feature maps].

    Dropout is omitted (it is the identity at inference time). Layers are shared, so the
    weights are exactly those of the trained model.
    """
    inp = keras.Input(model.input_shape[1:], name="image")
    x = model.get_layer(PREPROCESS_LAYER)(inp)
    feats = get_base(model)(x, training=False)
    pooled = model.get_layer(GAP_LAYER)(feats)
    probs = model.get_layer(CLASSIFIER_LAYER)(pooled)
    return keras.Model(inp, [probs, feats], name="mango_leaf_export")
