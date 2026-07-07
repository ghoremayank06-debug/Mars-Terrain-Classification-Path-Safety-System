import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import time

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from config import MODEL_PATH, IMG_SIZE, CLASSES

# Step 1: Load the CNN model and extract features

print("=" * 60)
print("ML MODEL COMPARISON")
print("=" * 60)

print("\nLoading CNN model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Build a feature extractor from the CNN
# This takes the output just before the final Dense(7) softmax layer
# We use GlobalAveragePooling2D output → 1280-dimensional feature vector
feature_extractor = tf.keras.models.Model(
    inputs=model.input,
    outputs=model.layers[-5].output  # Output of GAP layer (before Dense layers)
)

print(f"Feature extractor output shape: {feature_extractor.output_shape}")


# Step 2: Extract features from all images


ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator

data_gen = ImageDataGenerator(rescale=1./255)

print("\nLoading training data...")
train_data = data_gen.flow_from_directory(
    "dataset/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

print("Loading test data...")
test_data = data_gen.flow_from_directory(
    "dataset/test",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

print("\nExtracting CNN features from training images...")
train_features = feature_extractor.predict(train_data, verbose=1)
train_labels = train_data.classes

print("Extracting CNN features from test images...")
test_features = feature_extractor.predict(test_data, verbose=1)
test_labels = test_data.classes

print(f"\nTrain features shape: {train_features.shape}")
print(f"Test features shape: {test_features.shape}")

# Normalize features for SVM and KNN
scaler = StandardScaler()
train_features_scaled = scaler.fit_transform(train_features)
test_features_scaled = scaler.transform(test_features)


# Step 3: Train traditional ML models


models = {
    "SVM (RBF Kernel)": SVC(kernel='rbf', C=10, gamma='scale', probability=True),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, metric='minkowski'),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "Naive Bayes": GaussianNB()
}

results = {}

print("\n" + "=" * 60)
print("TRAINING AND EVALUATING MODELS")
print("=" * 60)

for name, clf in models.items():

    print(f"\n{'-' * 40}")
    print(f"Training: {name}")
    print(f"{'-' * 40}")

    start_time = time.time()

    # Use scaled features for SVM and KNN, raw for others
    if "SVM" in name or "KNN" in name:
        clf.fit(train_features_scaled, train_labels)
        y_pred = clf.predict(test_features_scaled)
    else:
        clf.fit(train_features, train_labels)
        y_pred = clf.predict(test_features)

    train_time = time.time() - start_time

    # Calculate metrics
    accuracy = accuracy_score(test_labels, y_pred) * 100

    report = classification_report(
        test_labels, y_pred,
        target_names=CLASSES,
        output_dict=True
    )

    cm = confusion_matrix(test_labels, y_pred)

    results[name] = {
        "accuracy": round(accuracy, 2),
        "training_time": round(train_time, 2),
        "precision": round(report["weighted avg"]["precision"] * 100, 2),
        "recall": round(report["weighted avg"]["recall"] * 100, 2),
        "f1_score": round(report["weighted avg"]["f1-score"] * 100, 2),
        "per_class": {
            cls: {
                "precision": round(report[cls]["precision"] * 100, 2),
                "recall": round(report[cls]["recall"] * 100, 2),
                "f1": round(report[cls]["f1-score"] * 100, 2)
            }
            for cls in CLASSES
        }
    }

    print(f"  Accuracy: {accuracy:.2f}%")
    print(f"  F1-Score: {report['weighted avg']['f1-score'] * 100:.2f}%")
    print(f"  Training Time: {train_time:.2f}s")


# Step 4: Add CNN results for comparison


print(f"\n{'-' * 40}")
print(f"Evaluating: CNN (MobileNetV2)")
print(f"{'-' * 40}")

cnn_pred = model.predict(test_data, verbose=1)
cnn_y_pred = np.argmax(cnn_pred, axis=1)

cnn_accuracy = accuracy_score(test_labels, cnn_y_pred) * 100

cnn_report = classification_report(
    test_labels, cnn_y_pred,
    target_names=CLASSES,
    output_dict=True
)

results["CNN (MobileNetV2)"] = {
    "accuracy": round(cnn_accuracy, 2),
    "training_time": "N/A (pre-trained)",
    "precision": round(cnn_report["weighted avg"]["precision"] * 100, 2),
    "recall": round(cnn_report["weighted avg"]["recall"] * 100, 2),
    "f1_score": round(cnn_report["weighted avg"]["f1-score"] * 100, 2),
    "per_class": {
        cls: {
            "precision": round(cnn_report[cls]["precision"] * 100, 2),
            "recall": round(cnn_report[cls]["recall"] * 100, 2),
            "f1": round(cnn_report[cls]["f1-score"] * 100, 2)
        }
        for cls in CLASSES
    }
}

print(f"  Accuracy: {cnn_accuracy:.2f}%")
print(f"  F1-Score: {cnn_report['weighted avg']['f1-score'] * 100:.2f}%")


# Step 5: Save results


os.makedirs("results", exist_ok=True)

with open("results/model_comparison.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to results/model_comparison.json")


# Step 6: Print comparison table


print("\n" + "=" * 60)
print("FINAL COMPARISON")
print("=" * 60)
print(f"\n  {'Model':<25s} {'Accuracy':>10s} {'F1-Score':>10s} {'Time':>10s}")
print(f"  {'-' * 55}")

# Sort by accuracy
sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)

for i, (name, data) in enumerate(sorted_results):
    marker = " *BEST*" if i == 0 else ""
    time_str = str(data['training_time']) + "s" if data['training_time'] != "N/A (pre-trained)" else "pre-trained"
    print(f"  {name:<25s} {data['accuracy']:>9.2f}% {data['f1_score']:>9.2f}% {time_str:>10s}{marker}")

print(f"\n{'=' * 60}")

# Step 7: Plot comparison bar chart

model_names = [name for name, _ in sorted_results]
accuracies = [data['accuracy'] for _, data in sorted_results]
f1_scores = [data['f1_score'] for _, data in sorted_results]

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(model_names))
width = 0.35

bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy (%)', color='#3498db', edgecolor='white')
bars2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score (%)', color='#2ecc71', edgecolor='white')

# Add value labels
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_ylabel('Score (%)', fontsize=12)
ax.set_title('Model Comparison: Accuracy & F1-Score', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15, ha='right')
ax.legend()
ax.set_ylim(0, 110)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()

plt.savefig("results/model_comparison.png", dpi=150)
print("Comparison chart saved to results/model_comparison.png")
plt.show()
