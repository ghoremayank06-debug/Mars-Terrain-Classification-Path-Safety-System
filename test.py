import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from config import MODEL_PATH, IMG_SIZE, CLASSES

# ── Create output folder for saved plots ──

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Load model and test data ──

model = tf.keras.models.load_model(MODEL_PATH)

test_gen = ImageDataGenerator(rescale=1./255)

test_data = test_gen.flow_from_directory(

    "dataset/test",

    target_size=(IMG_SIZE, IMG_SIZE),

    shuffle=False

)

# ── Predictions ──

pred = model.predict(test_data)

y_pred = np.argmax(pred, axis=1)

y_true = test_data.classes

# ══════════════════════════════════════════
# 1. Classification Report with class names
# ══════════════════════════════════════════

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASSES
)

print(report)

# ══════════════════════════════════════════
# 2. Confusion Matrix Heatmap
# ══════════════════════════════════════════

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=CLASSES,
    yticklabels=CLASSES
)

plt.title("Confusion Matrix", fontsize=16, fontweight='bold')
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
print(f"\nConfusion matrix saved to {RESULTS_DIR}/confusion_matrix.png")
plt.show()

# ══════════════════════════════════════════
# 3. Per-Class Accuracy Analysis
# ══════════════════════════════════════════

print("\n" + "=" * 60)
print("PER-CLASS ACCURACY ANALYSIS")
print("=" * 60)

per_class_acc = cm.diagonal() / cm.sum(axis=1)

overall_acc = np.sum(cm.diagonal()) / np.sum(cm)

print(f"\nOverall Accuracy: {overall_acc * 100:.1f}%\n")

for i, cls in enumerate(CLASSES):

    acc = per_class_acc[i] * 100

    bar = "#" * int(acc / 5) + "." * (20 - int(acc / 5))

    flag = "  * Below average" if acc < (overall_acc * 100) else ""

    print(f"  {cls:15s}  {bar}  {acc:5.1f}%{flag}")

# Find weakest class
weakest_idx = np.argmin(per_class_acc)
print(f"\n  Weakest class: {CLASSES[weakest_idx]} ({per_class_acc[weakest_idx] * 100:.1f}%)")

# Find strongest class
strongest_idx = np.argmax(per_class_acc)
print(f"  Strongest class: {CLASSES[strongest_idx]} ({per_class_acc[strongest_idx] * 100:.1f}%)")

# ══════════════════════════════════════════
# 4. ROC/AUC Curves (One-vs-Rest)
# ══════════════════════════════════════════

print("\n" + "=" * 60)
print("ROC/AUC ANALYSIS")
print("=" * 60)

# Binarize true labels for one-vs-rest ROC
n_classes = len(CLASSES)
y_true_bin = label_binarize(y_true, classes=range(n_classes))

# Compute ROC curve and AUC for each class
fpr = {}
tpr = {}
roc_auc = {}

for i in range(n_classes):

    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], pred[:, i])

    roc_auc[i] = auc(fpr[i], tpr[i])

    print(f"  {CLASSES[i]:15s}  AUC = {roc_auc[i]:.3f}")

# Plot all ROC curves
plt.figure(figsize=(10, 8))

colors = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6']

for i in range(n_classes):

    plt.plot(
        fpr[i], tpr[i],
        color=colors[i],
        linewidth=2,
        label=f"{CLASSES[i]} (AUC = {roc_auc[i]:.2f})"
    )

# Diagonal reference line (random classifier)
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC = 0.50)')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC Curves (One-vs-Rest)", fontsize=16, fontweight='bold')
plt.legend(loc="lower right", fontsize=9)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(os.path.join(RESULTS_DIR, "roc_curves.png"), dpi=150)
print(f"\n  ROC curves saved to {RESULTS_DIR}/roc_curves.png")
plt.show()

# ── Summary ──

print("\n" + "=" * 60)
print("ALL RESULTS SAVED TO:", RESULTS_DIR)
print("=" * 60)