# Mars Terrain Classification & Path Safety System 🔴

An AI-powered computer vision and risk-assessment platform designed to classify Martian surface hazards and score navigation paths for autonomous rovers. 

This project utilizes **Transfer Learning (MobileNetV2)**, features **Explainable AI (Grad-CAM)** to audit model attention, and implements a multi-model benchmarking engine comparing deep learning with traditional classifiers.

---

## 🚀 Key Features

* **Multi-class Geological Classification**: Identifies 7 categories of Martian terrain (*bright dune, crater, dark dune, impact ejecta, slope streak, spider, swiss cheese*) with configured risk ratings.
* **Explainable AI (Grad-CAM)**: Visualizes model focus areas by superimposing heatmaps generated via custom gradient calculations (`tf.GradientTape`).
* **Rover Path Safety Scorer**: Evaluates sequential waypoints, computing a cumulative safety score out of 100 and generating routing decisions (*Safe*, *Proceed with Caution*, *Unsafe*).
* **Multi-Model Benchmarks**: Extrapolates 1280-dimensional CNN features to train and evaluate SVM, KNN, Random Forest, and Naive Bayes classifiers.

---

## 📈 Model Performance & Benchmarks

The project compared a direct deep-learning classifier with traditional models fitted on the CNN's feature embeddings:

| Model | Accuracy (%) | Weighted F1-Score (%) |
| :--- | :---: | :---: |
| **SVM (RBF Kernel)** | **97.36%** | **97.31%** |
| **KNN (k=5)** | 96.83% | 96.73% |
| **Random Forest** | 96.57% | 96.46% |
| **CNN (MobileNetV2)** | 95.25% | 95.49% |
| **Naive Bayes** | 91.82% | 92.13% |

*Note: The SVM classifier utilizing CNN embeddings achieved the highest performance, outperforming the raw end-to-end CNN model.*

---

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/mars-terrain-project.git
   cd mars-terrain-project
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit Dashboard**:
   ```bash
   streamlit run app.py
   ```

---

## 📂 Project Structure

* `app.py`: Streamlit dashboard and user interface.
* `train.py`: Two-stage model training and fine-tuning.
* `config.py`: Configuration parameters, terrain details, and risk scores.
* `gradcam.py`: Custom Grad-CAM logic.
* `compare_models.py`: Feature extraction and benchmark training.
* `augment_minority.py`: Dataset balancing script.
* `requirements.txt`: Package dependencies.
* `results/`: Contains evaluation metrics, confusion matrices, and ROC curves.
