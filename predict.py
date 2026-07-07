import tensorflow as tf
import numpy as np
import csv
import os
import sys
from PIL import Image
from config import CLASSES, TERRAIN_RISK, TERRAIN_INFO, MODEL_PATH, IMG_SIZE
from gradcam import gradcam_predict

model = tf.keras.models.load_model(MODEL_PATH)


def predict(img_path, show_info=True, save_gradcam=False):
    """
    Predict terrain type for a single image.

    Args:
        img_path: Path to the image file.
        show_info: If True, prints terrain description.
        save_gradcam: If True, saves Grad-CAM visualization.
    """

    gradcam_path = None

    if save_gradcam:
        os.makedirs("results/gradcam", exist_ok=True)
        basename = os.path.splitext(os.path.basename(img_path))[0]
        gradcam_path = f"results/gradcam/{basename}_gradcam.png"

    terrain, confidence, _ = gradcam_predict(
        model, img_path, CLASSES, save_path=gradcam_path
    )

    print(f"\n{'=' * 50}")
    print(f"  Image: {os.path.basename(img_path)}")
    print(f"  Terrain: {terrain}")
    print(f"  Confidence: {confidence:.2f}%")
    print(f"  Rover Decision: {TERRAIN_RISK[terrain]}")

    if show_info:
        info = TERRAIN_INFO[terrain]
        print(f"\n  📖 What is '{terrain}'?")
        print(f"     {info['description']}")
        print(f"\n  ⚠ Why is it risky?")
        print(f"     {info['risk_reason']}")
        print(f"\n  🔬 How does it form?")
        print(f"     {info['formation']}")

    if gradcam_path:
        print(f"\n  🔥 Grad-CAM saved to: {gradcam_path}")

    print(f"{'=' * 50}")

    return terrain, confidence


def batch_predict(folder_path, save_gradcam=False):
    """
    Predict terrain for all images in a folder and export a CSV report.

    Args:
        folder_path: Path to folder containing images.
        save_gradcam: If True, saves Grad-CAM for each image.

    Returns:
        results: List of dicts with prediction results.
    """

    supported_ext = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

    # Collect all image files
    image_files = []
    for root, dirs, files in os.walk(folder_path):
        for f in files:
            if f.lower().endswith(supported_ext):
                image_files.append(os.path.join(root, f))

    if not image_files:
        print(f"No images found in {folder_path}")
        return []

    print(f"\nFound {len(image_files)} images in '{folder_path}'")
    print(f"Processing...\n")

    results = []

    for i, img_path in enumerate(image_files):

        gradcam_path = None
        if save_gradcam:
            os.makedirs("results/gradcam", exist_ok=True)
            basename = os.path.splitext(os.path.basename(img_path))[0]
            gradcam_path = f"results/gradcam/{basename}_gradcam.png"

        terrain, confidence, _ = gradcam_predict(
            model, img_path, CLASSES, save_path=gradcam_path
        )

        risk = TERRAIN_RISK[terrain]

        results.append({
            'filename': os.path.basename(img_path),
            'filepath': img_path,
            'terrain': terrain,
            'confidence': round(confidence, 2),
            'risk_level': risk
        })

        print(f"  [{i+1}/{len(image_files)}] {os.path.basename(img_path):30s} → {terrain:15s} ({confidence:.1f}%) [{risk}]")

    # Save to CSV
    os.makedirs("results", exist_ok=True)
    csv_path = "results/batch_predictions.csv"

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'filepath', 'terrain', 'confidence', 'risk_level'])
        writer.writeheader()
        writer.writerows(results)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"BATCH PREDICTION SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Total images: {len(results)}")

    terrain_counts = {}
    for r in results:
        terrain_counts[r['terrain']] = terrain_counts.get(r['terrain'], 0) + 1

    for terrain, count in sorted(terrain_counts.items(), key=lambda x: -x[1]):
        print(f"  {terrain:15s}: {count} images ({count/len(results)*100:.1f}%)")

    avg_conf = sum(r['confidence'] for r in results) / len(results)
    print(f"\n  Average confidence: {avg_conf:.1f}%")
    print(f"  CSV report saved to: {csv_path}")

    if save_gradcam:
        print(f"  Grad-CAM images saved to: results/gradcam/")

    print(f"{'=' * 60}")

    return results


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  Single image:  python predict.py <image_path>")
        print("  Batch folder:  python predict.py --batch <folder_path>")
        print("  With Grad-CAM: python predict.py --gradcam <image_path>")
        print("  Batch + CAM:   python predict.py --batch --gradcam <folder_path>")
        print("\nExample:")
        print("  python predict.py dataset/test/crater/5390.jpg")
        print("  python predict.py --gradcam dataset/test/crater/5390.jpg")
        print("  python predict.py --batch dataset/test/crater")
        print("  python predict.py --batch --gradcam dataset/test/crater")
        sys.exit(1)

    args = sys.argv[1:]
    use_batch = "--batch" in args
    use_gradcam = "--gradcam" in args

    # Remove flags to get the path
    path = [a for a in args if not a.startswith("--")]

    if not path:
        print("Error: No image or folder path provided.")
        sys.exit(1)

    path = path[0]

    if use_batch:
        batch_predict(path, save_gradcam=use_gradcam)
    else:
        predict(path, show_info=True, save_gradcam=use_gradcam)