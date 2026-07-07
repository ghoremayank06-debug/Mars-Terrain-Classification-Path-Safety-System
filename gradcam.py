import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from config import IMG_SIZE


def _find_last_conv_layer(model):
    """
    Find the last Conv2D layer in the model, including inside nested models
    like MobileNetV2.
    """
    # First check top-level layers
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name, model

    # Check inside nested models (e.g., MobileNetV2 base model)
    for layer in reversed(model.layers):
        if hasattr(layer, 'layers'):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, tf.keras.layers.Conv2D):
                    return sub_layer.name, layer

    raise ValueError("No Conv2D layer found in the model.")


def generate_gradcam(model, img_array, class_idx):
    """
    Generate a Grad-CAM heatmap for a given image and predicted class.

    Args:
        model: The trained Keras model.
        img_array: Preprocessed image array of shape (1, H, W, 3).
        class_idx: Index of the target class.

    Returns:
        heatmap: A numpy array of the Grad-CAM heatmap (H, W), values in [0, 1].
    """

    conv_layer_name, conv_model = _find_last_conv_layer(model)

    # Build a model that outputs both conv layer activations and final predictions
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[
            conv_model.get_layer(conv_layer_name).output,
            model.output
        ]
    )

    # Compute gradients of predicted class w.r.t. conv layer output
    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_array)
        class_output = predictions[:, class_idx]

    grads = tape.gradient(class_output, conv_output)

    # Global average pooling of gradients → channel importance weights
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight each channel by its importance and sum
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ReLU + normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def overlay_gradcam(img_path, heatmap, alpha=0.4, save_path=None):
    """
    Overlay the Grad-CAM heatmap on the original image.

    Args:
        img_path: Path to the original image file.
        heatmap: The Grad-CAM heatmap array.
        alpha: Transparency of the heatmap overlay.
        save_path: If provided, saves the 3-panel visualization.

    Returns:
        superimposed_img: The overlaid image as a numpy array.
    """

    # Load and resize original image
    img = Image.open(img_path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img)

    # Resize heatmap to match image
    heatmap_resized = np.uint8(255 * heatmap)
    heatmap_resized = Image.fromarray(heatmap_resized).resize(
        (IMG_SIZE, IMG_SIZE), Image.BILINEAR
    )
    heatmap_resized = np.array(heatmap_resized)

    # Apply jet colormap
    colormap = plt.cm.jet(heatmap_resized / 255.0)[:, :, :3]
    colormap = np.uint8(255 * colormap)

    # Blend original + heatmap
    superimposed = (colormap * alpha + img * (1 - alpha)).astype(np.uint8)

    if save_path:
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)
        plt.imshow(img)
        plt.title("Original Image")
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.imshow(heatmap_resized, cmap='jet')
        plt.title("Grad-CAM Heatmap")
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.imshow(superimposed)
        plt.title("Overlay")
        plt.axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    return superimposed


def gradcam_predict(model, img_path, classes, save_path=None):
    """
    Run prediction + Grad-CAM visualization on a single image.

    Args:
        model: The trained Keras model.
        img_path: Path to the image file.
        classes: List of class names.
        save_path: If provided, saves the Grad-CAM visualization.

    Returns:
        terrain: Predicted class name.
        confidence: Prediction confidence percentage.
        heatmap: The raw Grad-CAM heatmap.
    """

    # Preprocess
    img = Image.open(img_path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    pred = model.predict(img_array, verbose=0)
    idx = np.argmax(pred)
    terrain = classes[idx]
    confidence = np.max(pred) * 100

    # Generate Grad-CAM
    heatmap = generate_gradcam(model, img_array, idx)

    # Overlay and save
    if save_path:
        overlay_gradcam(img_path, heatmap, save_path=save_path)

    return terrain, confidence, heatmap
