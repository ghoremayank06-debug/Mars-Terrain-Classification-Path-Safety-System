"""
Augment minority classes to balance the dataset.
Creates augmented copies of underrepresented classes (spider, impact ejecta)
so the model gets more training examples for them.
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf

ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator

TRAIN_DIR = "dataset/train"
TARGET_COUNT = 400  # Target number of images per minority class

# Heavy augmentation for generating new images
aug = ImageDataGenerator(
    rotation_range=40,
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.5, 1.5],
    width_shift_range=0.25,
    height_shift_range=0.25,
    shear_range=0.25,
    channel_shift_range=40.0,
    fill_mode='nearest'
)

# Check current class counts
print("Current class distribution:")
print("-" * 40)

classes_to_augment = []

for cls in sorted(os.listdir(TRAIN_DIR)):
    cls_path = os.path.join(TRAIN_DIR, cls)
    if os.path.isdir(cls_path):
        count = len([f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f))])
        print(f"  {cls:20s}: {count} images")
        if count < TARGET_COUNT:
            classes_to_augment.append((cls, cls_path, count))

print(f"\nClasses to augment (target: {TARGET_COUNT} each):")

for cls, cls_path, count in classes_to_augment:
    needed = TARGET_COUNT - count
    print(f"  {cls}: {count} -> {TARGET_COUNT} (need {needed} more)")

# Generate augmented images
print("\n" + "=" * 40)
print("GENERATING AUGMENTED IMAGES")
print("=" * 40)

for cls, cls_path, count in classes_to_augment:
    needed = TARGET_COUNT - count

    # Load all existing images for this class
    images = []
    for fname in os.listdir(cls_path):
        fpath = os.path.join(cls_path, fname)
        if os.path.isfile(fpath):
            try:
                img = Image.open(fpath).convert('RGB')
                img = img.resize((227, 227))
                images.append(np.array(img))
            except Exception:
                continue

    images = np.array(images)

    print(f"\n  Augmenting '{cls}': generating {needed} new images...")

    generated = 0

    # Generate augmented images
    for batch in aug.flow(images, batch_size=1, save_to_dir=cls_path,
                          save_prefix=f"aug_{cls.replace(' ', '_')}",
                          save_format='jpeg'):
        generated += 1
        if generated >= needed:
            break

    new_count = len([f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f))])
    print(f"  Done! '{cls}' now has {new_count} images.")

# Final count
print("\n" + "=" * 40)
print("UPDATED CLASS DISTRIBUTION")
print("=" * 40)

for cls in sorted(os.listdir(TRAIN_DIR)):
    cls_path = os.path.join(TRAIN_DIR, cls)
    if os.path.isdir(cls_path):
        count = len([f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f))])
        print(f"  {cls:20s}: {count} images")

print("\nDone! Now retrain with: python train.py")
