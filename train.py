import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator
MobileNetV2 = tf.keras.applications.MobileNetV2

Dense = tf.keras.layers.Dense
GlobalAveragePooling2D = tf.keras.layers.GlobalAveragePooling2D
Dropout = tf.keras.layers.Dropout
BatchNormalization = tf.keras.layers.BatchNormalization

Model = tf.keras.models.Model

EarlyStopping = tf.keras.callbacks.EarlyStopping
ModelCheckpoint = tf.keras.callbacks.ModelCheckpoint
ReduceLROnPlateau = tf.keras.callbacks.ReduceLROnPlateau

from sklearn.utils.class_weight import compute_class_weight
from config import IMG_SIZE, MODEL_PATH, BEST_MODEL_PATH

BATCH_SIZE = 32
EPOCHS = 25

train_dir = "dataset/train"
val_dir = "dataset/val"

print("Loading dataset...")

#  More augmentation ──
train_gen = ImageDataGenerator(

    rescale=1./255,

    rotation_range=40,

    zoom_range=0.3,

    horizontal_flip=True,

    vertical_flip=True,

    brightness_range=[0.6, 1.4],

    width_shift_range=0.2,

    height_shift_range=0.2,

    shear_range=0.2,

    channel_shift_range=30.0,

    fill_mode='nearest'

)

val_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(

    train_dir,

    target_size=(IMG_SIZE, IMG_SIZE),

    batch_size=BATCH_SIZE,

    class_mode='categorical'

)

val_data = val_gen.flow_from_directory(

    val_dir,

    target_size=(IMG_SIZE, IMG_SIZE),

    batch_size=BATCH_SIZE,

    class_mode='categorical'

)

print("Classes:", train_data.class_indices)

# WEIGHT

weights = compute_class_weight(

    class_weight='balanced',

    classes=np.unique(train_data.classes),

    y=train_data.classes

)

class_weights = dict(enumerate(weights))

print("Class weights:", class_weights)

# LOAD MODEL

base_model = MobileNetV2(

    input_shape=(IMG_SIZE, IMG_SIZE, 3),

    include_top=False,

    weights='imagenet'

)

base_model.trainable = False

x = base_model.output

x = GlobalAveragePooling2D()(x)

#  Second Dense layer ──

x = Dense(256, activation='relu')(x)

x = BatchNormalization()(x)

x = Dropout(0.5)(x)

x = Dense(128, activation='relu')(x)

x = BatchNormalization()(x)

x = Dropout(0.3)(x)

output = Dense(7, activation='softmax')(x)

model = Model(

    inputs=base_model.input,

    outputs=output

)

model.compile(

    optimizer='adam',

    loss='categorical_crossentropy',

    metrics=['accuracy']

)

model.summary()

# ── IMPROVEMENT 6: Save as .keras format ──

callbacks = [

    EarlyStopping(

        monitor='val_loss',

        patience=5,

        restore_best_weights=True

    ),

    ModelCheckpoint(

        BEST_MODEL_PATH,

        monitor='val_accuracy',

        save_best_only=True

    ),

    ReduceLROnPlateau(

        monitor='val_loss',

        factor=0.3,

        patience=3

    )

]

print("Training started...")

history = model.fit(

    train_data,

    validation_data=val_data,

    epochs=EPOCHS,

    callbacks=callbacks,

    class_weight=class_weights

)

# ── IMPROVEMENT 1 & 2: Fine-tune only top layers + use callbacks ──

print("Fine tuning started (top 30 layers only)...")

base_model.trainable = True

# Freeze all layers except the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(

    optimizer=tf.keras.optimizers.Adam(1e-5),

    loss='categorical_crossentropy',

    metrics=['accuracy']

)

# Reuse callbacks during fine-tuning
history_fine = model.fit(

    train_data,

    validation_data=val_data,

    epochs=10,

    callbacks=callbacks,

    class_weight=class_weights

)

model.save(MODEL_PATH)

print("Training Complete")

# PLOT ACCURACY (combined initial + fine-tuning)

acc = history.history['accuracy'] + history_fine.history['accuracy']
val_acc = history.history['val_accuracy'] + history_fine.history['val_accuracy']

plt.plot(acc)

plt.plot(val_acc)

plt.title("Model Accuracy")

plt.ylabel("Accuracy")

plt.xlabel("Epoch")

plt.legend(["Train", "Validation"])

plt.show()

# PLOT LOSS (combined initial + fine-tuning)

loss = history.history['loss'] + history_fine.history['loss']
val_loss = history.history['val_loss'] + history_fine.history['val_loss']

plt.plot(loss)

plt.plot(val_loss)

plt.title("Model Loss")

plt.ylabel("Loss")

plt.xlabel("Epoch")

plt.legend(["Train", "Validation"])

plt.show()