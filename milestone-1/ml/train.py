# ml/train.py
import os
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# -----------------------
# helpers to load fer2013 csv
# -----------------------
FER_LABELS = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral",
}

def load_fer_csv(csv_path):
    df = pd.read_csv(csv_path)
    # columns: emotion,pixels,Usage (Training,PublicTest,PrivateTest)
    # parse pixels (space separated)
    def parse_pixels(px_str):
        arr = np.fromstring(px_str, sep=' ', dtype=np.uint8)
        return arr.reshape(48,48)
    X = np.stack(df['pixels'].apply(parse_pixels).values).astype('float32') / 255.0
    y = df['emotion'].values.astype(int)
    usage = df.get('Usage', None)
    return X, y, usage

# -----------------------
# models
# -----------------------
from tensorflow.keras import layers, models

def build_simple_cnn(input_shape=(48,48,1), n_classes=7):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32,3,activation='relu',padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(64,3,activation='relu',padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(128,3,activation='relu',padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(n_classes, activation='softmax'),
    ])
    return model

def build_transfer_efficientnet(input_shape=(224,224,3), n_classes=7):
    base = tf.keras.applications.EfficientNetB0(include_top=False, input_shape=input_shape, weights='imagenet')
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    model = models.Model(inputs=base.input, outputs=out)
    # freeze base initially
    for layer in base.layers:
        layer.trainable = False
    return model

# -----------------------
# training pipeline
# -----------------------
def train(args):
    os.makedirs('models', exist_ok=True)
    X, y, usage = load_fer_csv(args.dataset)

    # If the CSV has Usage column, split by it; otherwise do stratified split
    if usage is not None:
        train_idx = np.where(usage == 'Training')[0]
        val_idx = np.where(usage == 'PublicTest')[0]
        test_idx = np.where(usage == 'PrivateTest')[0]
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        X_test, y_test = X[test_idx], y[test_idx]
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, stratify=y_train, random_state=42)

    n_classes = len(np.unique(y))
    print("Shapes:", X_train.shape, X_val.shape, X_test.shape, "classes:", n_classes)

    if args.model == 'simple':
        # expand channel
        X_train_c = np.expand_dims(X_train, -1)
        X_val_c = np.expand_dims(X_val, -1)
        X_test_c = np.expand_dims(X_test, -1)
        input_shape = X_train_c.shape[1:]
        model = build_simple_cnn(input_shape=input_shape, n_classes=n_classes)
        train_gen = ImageDataGenerator(
            rotation_range=10, width_shift_range=0.1, height_shift_range=0.1, horizontal_flip=True
        ).flow(X_train_c, to_categorical(y_train), batch_size=args.batch_size)
        val_data = (X_val_c, to_categorical(y_val))
    else:
        # transfer: resize to 224x224 and convert to 3 channels
        def upsample_stack(arr):
            import cv2
            out = []
            for im in arr:
                im_rgb = cv2.resize(im, (224,224))
                im_rgb = np.stack([im_rgb,im_rgb,im_rgb], axis=-1)
                out.append(im_rgb)
            return np.array(out)
        X_train_c = upsample_stack(X_train)
        X_val_c = upsample_stack(X_val)
        X_test_c = upsample_stack(X_test)
        input_shape = X_train_c.shape[1:]
        model = build_transfer_efficientnet(input_shape=input_shape, n_classes=n_classes)
        train_gen = ImageDataGenerator(
            rotation_range=10, width_shift_range=0.1, height_shift_range=0.1, horizontal_flip=True,
            preprocessing_function=tf.keras.applications.efficientnet.preprocess_input
        ).flow(X_train_c, to_categorical(y_train), batch_size=args.batch_size)
        val_data = (tf.keras.applications.efficientnet.preprocess_input(X_val_c), to_categorical(y_val))

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    callbacks = [
        ModelCheckpoint('models/best_model.h5', save_best_only=True, monitor='val_accuracy', mode='max'),
        EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4),
    ]

    steps = max(1, len(X_train)//args.batch_size)
    model.fit(train_gen,
              epochs=args.epochs,
              steps_per_epoch=steps,
              validation_data=val_data,
              callbacks=callbacks)

    # final evaluate
    if args.model == 'simple':
        test_x = np.expand_dims(X_test, -1)
    else:
        test_x = tf.keras.applications.efficientnet.preprocess_input(X_test_c)
    test_y = to_categorical(y_test)
    loss, acc = model.evaluate(test_x, test_y, verbose=1)
    print("Test accuracy:", acc)
    model.save('models/model.h5')
    print("Saved models/model.h5")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="path to fer2013.csv")
    p.add_argument("--model", choices=['simple','transfer'], default='simple')
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    args = p.parse_args()
    train(args)
