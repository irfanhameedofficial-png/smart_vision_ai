import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, VGG16, ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

IMG_SIZE = (224, 224)
NUM_CLASSES = 25

def build_efficientnet_model(weights_path):
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = layers.Lambda(lambda z: tf.keras.applications.efficientnet.preprocess_input(tf.cast(z, tf.float32)))(inputs)
    base = EfficientNetB0(include_top=False, weights='imagenet')
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.load_weights(weights_path)
    return model

def build_mobilenet_model(weights_path):
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = layers.Lambda(lambda z: tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(z, tf.float32)))(inputs)
    base = MobileNetV2(include_top=False, weights='imagenet')
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.load_weights(weights_path)
    return model

def build_vgg16_model(weights_path):
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = layers.Lambda(lambda z: tf.keras.applications.vgg16.preprocess_input(tf.cast(z, tf.float32)))(inputs)
    base = VGG16(include_top=False, weights='imagenet')
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.load_weights(weights_path)
    return model

# -------------------------
# NEW: ResNet50
# -------------------------
def build_resnet50_model(weights_path):
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = layers.Lambda(lambda z: resnet_preprocess(tf.cast(z, tf.float32)))(inputs)
    base = ResNet50(include_top=False, weights='imagenet')
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.load_weights(weights_path)
    return model
