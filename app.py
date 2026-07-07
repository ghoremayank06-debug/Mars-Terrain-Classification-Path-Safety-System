import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import json
import os
from PIL import Image
from config import CLASSES, TERRAIN_RISK, TERRAIN_RISK_SCORE, TERRAIN_INFO, MODEL_PATH, IMG_SIZE
from gradcam import generate_gradcam

# ── Page Config ──

st.set_page_config(
    page_title="Mars Terrain Classifier",
    page_icon="🔴",
    layout="wide"
)

# ── Load Model ──

model = tf.keras.models.load_model(MODEL_PATH)

# ── Header ──

st.title("Mars Terrain Classification System")
st.caption("AI-Based Terrain Classification for Autonomous Rover Navigation")

# ── Tabs for structured navigation ──

tab1, tab2, tab3 = st.tabs([
    "Terrain Classification",
    "Path Safety Scorer",
    "Model Comparison"
])

# Terrain Classification

with tab1:

    file = st.file_uploader(
        "Upload a Mars terrain image",
        type=["jpg", "png", "jpeg"]
    )

    if file:

        image = Image.open(file).convert('RGB')

        # ── Layout: Image on left, Results on right ──

        col_img, col_result = st.columns([1, 1])

        with col_img:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        img = image.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, 0)

        pred = model.predict(img_array)
        idx = np.argmax(pred)
        terrain = CLASSES[idx]
        confidence = np.max(pred) * 100
        risk = TERRAIN_RISK[terrain]
        probabilities = pred[0] * 100

        with col_result:
            st.subheader("Prediction Results")

            st.metric(label="Terrain Type", value=terrain.title())
            st.metric(label="Confidence", value=f"{confidence:.2f}%")
            st.metric(label="Risk Level", value=risk)

            # Color-coded risk alert
            if risk == "Very Dangerous":
                st.error(f"Rover Decision: {risk} — Avoid this terrain!")
            elif risk == "Danger":
                st.warning(f"Rover Decision: {risk} — Proceed with extreme caution!")
            elif risk == "Moderate Risk":
                st.info(f"Rover Decision: {risk} — Navigate carefully.")
            elif risk == "Low Risk":
                st.success(f"Rover Decision: {risk} — Safe to traverse.")
            else:
                st.write(f"Rover Decision: {risk}")

        # Detailed Analysis (collapsible sections)

        st.divider()

        # Top-3 Predictions + All-Class Table side by side
        col_chart, col_table = st.columns([1, 1])

        with col_chart:
            st.subheader("Top-3 Predictions")

            top3_idx = np.argsort(probabilities)[::-1][:3]
            top3_classes = [CLASSES[i] for i in top3_idx]
            top3_probs = [probabilities[i] for i in top3_idx]

            fig, ax = plt.subplots(figsize=(6, 2.5))

            colors = ['#2ecc71' if i == 0 else '#3498db' if i == 1 else '#95a5a6' for i in range(3)]

            bars = ax.barh(
                top3_classes[::-1], top3_probs[::-1],
                color=colors[::-1], edgecolor='white', height=0.5
            )

            for bar, prob in zip(bars, top3_probs[::-1]):
                ax.text(
                    bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f'{prob:.1f}%', va='center', fontsize=10, fontweight='bold'
                )

            ax.set_xlim(0, 110)
            ax.set_xlabel("Confidence (%)")
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            plt.tight_layout()

            st.pyplot(fig)
            plt.close()

        with col_table:
            st.subheader("All-Class Probabilities")

            prob_data = {
                'Terrain': [c.title() for c in CLASSES],
                'Confidence (%)': [f"{probabilities[i]:.2f}" for i in range(len(CLASSES))],
                'Risk Level': [TERRAIN_RISK[c] for c in CLASSES]
            }

            df = pd.DataFrame(prob_data)
            df['_sort'] = [float(x) for x in df['Confidence (%)']]
            df = df.sort_values('_sort', ascending=False).drop(columns=['_sort']).reset_index(drop=True)
            df.index = df.index + 1

            st.dataframe(df, use_container_width=True, hide_index=False)

        # Grad-CAM

        st.divider()
        st.subheader("Grad-CAM: Where is the model looking?")

        heatmap = generate_gradcam(model, img_array, idx)

        heatmap_resized = np.uint8(255 * heatmap)
        heatmap_resized = Image.fromarray(heatmap_resized).resize(
            (IMG_SIZE, IMG_SIZE), Image.BILINEAR
        )
        heatmap_resized = np.array(heatmap_resized)

        colormap = plt.cm.jet(heatmap_resized / 255.0)[:, :, :3]
        colormap = np.uint8(255 * colormap)

        original = np.array(img)
        alpha = 0.4
        superimposed = (colormap * alpha + original * (1 - alpha)).astype(np.uint8)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(original, caption="Original", use_container_width=True)
        with col2:
            heatmap_colored = np.uint8(255 * plt.cm.jet(heatmap_resized / 255.0)[:, :, :3])
            st.image(heatmap_colored, caption="Heatmap", use_container_width=True)
        with col3:
            st.image(superimposed, caption="Overlay", use_container_width=True)

        st.caption("Red/Yellow = high attention regions. Blue = low attention. The overlay shows where the model focused to make its prediction.")

        # ── Terrain Info ──

        st.divider()
        st.subheader(f"About '{terrain.title()}'")

        info = TERRAIN_INFO[terrain]

        info_col1, info_col2 = st.columns([2, 1])

        with info_col1:
            st.markdown(f"**Description:** {info['description']}")
            st.markdown(f"**Formation:** {info['formation']}")

        with info_col2:
            st.markdown(f"**Risk Reason:**")
            st.markdown(info['risk_reason'])


# TAB 2: Rover Path Safety Scorer


with tab2:

    st.markdown(
        "Upload multiple terrain images representing waypoints along a rover's path. "
        "The system classifies each waypoint, calculates an overall safety score, and "
        "recommends whether the path is safe to traverse."
    )

    path_files = st.file_uploader(
        "Upload waypoint images (2-10 images)",
        type=["jpg", "png", "jpeg"],
        accept_multiple_files=True,
        key="path_uploader"
    )

    if path_files and len(path_files) >= 2:

        waypoints = []

        for i, pf in enumerate(path_files):
            wp_image = Image.open(pf).convert('RGB')
            wp_img = wp_image.resize((IMG_SIZE, IMG_SIZE))
            wp_array = np.array(wp_img) / 255.0
            wp_array = np.expand_dims(wp_array, 0)
            wp_pred = model.predict(wp_array, verbose=0)
            wp_idx = np.argmax(wp_pred)
            wp_terrain = CLASSES[wp_idx]
            wp_confidence = np.max(wp_pred) * 100
            wp_risk_score = TERRAIN_RISK_SCORE[wp_terrain]

            waypoints.append({
                'waypoint': i + 1,
                'filename': pf.name,
                'image': wp_image,
                'terrain': wp_terrain,
                'confidence': wp_confidence,
                'risk_label': TERRAIN_RISK[wp_terrain],
                'risk_score': wp_risk_score
            })

        # Waypoint images
        cols = st.columns(min(len(waypoints), 5))
        for i, wp in enumerate(waypoints):
            with cols[i % 5]:
                st.image(wp['image'], caption=f"WP {wp['waypoint']}: {wp['terrain'].title()}", use_container_width=True)

        st.divider()

        # Scores
        avg_risk = sum(wp['risk_score'] for wp in waypoints) / len(waypoints)
        safety_score = max(0, 100 - avg_risk)
        most_dangerous = max(waypoints, key=lambda x: x['risk_score'])

        col_s1, col_s2, col_s3 = st.columns(3)

        with col_s1:
            st.metric(label="Overall Safety Score", value=f"{safety_score:.0f}/100")
        with col_s2:
            st.metric(label="Waypoints Analyzed", value=len(waypoints))
        with col_s3:
            st.metric(
                label="Most Dangerous Waypoint",
                value=f"WP {most_dangerous['waypoint']}",
                delta=f"{most_dangerous['terrain'].title()} ({most_dangerous['risk_label']})",
                delta_color="inverse"
            )

        # Recommendation
        if safety_score >= 70:
            st.success(
                f"PATH IS SAFE (Score: {safety_score:.0f}/100) — "
                f"The route has predominantly low-risk terrain. Rover can proceed."
            )
        elif safety_score >= 40:
            st.warning(
                f"PROCEED WITH CAUTION (Score: {safety_score:.0f}/100) — "
                f"Moderate risk detected. Waypoint {most_dangerous['waypoint']} "
                f"({most_dangerous['terrain'].title()}) requires careful navigation."
            )
        else:
            st.error(
                f"UNSAFE PATH (Score: {safety_score:.0f}/100) — "
                f"High-risk terrain detected. Consider rerouting around Waypoint "
                f"{most_dangerous['waypoint']} ({most_dangerous['terrain'].title()})."
            )

        st.progress(int(safety_score))

        # Waypoint details table
        with st.expander("View Detailed Waypoint Analysis"):
            wp_table = {
                'Waypoint': [f"WP {wp['waypoint']}" for wp in waypoints],
                'Image': [wp['filename'] for wp in waypoints],
                'Terrain': [wp['terrain'].title() for wp in waypoints],
                'Confidence (%)': [f"{wp['confidence']:.1f}" for wp in waypoints],
                'Risk Level': [wp['risk_label'] for wp in waypoints],
                'Risk Score': [wp['risk_score'] for wp in waypoints]
            }

            st.dataframe(pd.DataFrame(wp_table), use_container_width=True, hide_index=True)

    elif path_files and len(path_files) < 2:
        st.info("Please upload at least 2 waypoint images to analyze a path.")


# TAB 3: Model Comparison

with tab3:

    st.markdown(
        "Comparison of CNN (MobileNetV2) with traditional ML models trained on "
        "CNN-extracted features from the same dataset."
    )

    comparison_path = "results/model_comparison.json"

    if os.path.exists(comparison_path):

        with open(comparison_path, "r") as f:
            comparison = json.load(f)

        sorted_models = sorted(comparison.items(), key=lambda x: x[1]['accuracy'], reverse=True)

        # Bar chart
        model_names = [name for name, _ in sorted_models]
        accuracies = [data['accuracy'] for _, data in sorted_models]
        f1_scores = [data['f1_score'] for _, data in sorted_models]

        fig, ax = plt.subplots(figsize=(10, 4.5))
        x = np.arange(len(model_names))
        width = 0.35

        bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy (%)', color='#3498db', edgecolor='white')
        bars2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score (%)', color='#2ecc71', edgecolor='white')

        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_ylabel('Score (%)')
        ax.set_title('Model Comparison: Accuracy & F1-Score', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=15, ha='right')
        ax.legend()
        ax.set_ylim(0, 110)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close()

        # Comparison table
        table_data = {
            'Model': [], 'Accuracy (%)': [], 'Precision (%)': [],
            'Recall (%)': [], 'F1-Score (%)': []
        }
        for name, data in sorted_models:
            table_data['Model'].append(name)
            table_data['Accuracy (%)'].append(data['accuracy'])
            table_data['Precision (%)'].append(data['precision'])
            table_data['Recall (%)'].append(data['recall'])
            table_data['F1-Score (%)'].append(data['f1_score'])

        comp_df = pd.DataFrame(table_data)
        comp_df.index = comp_df.index + 1

        st.dataframe(comp_df, use_container_width=True, hide_index=False)

        # Key insight
        best_model = sorted_models[0][0]
        best_acc = sorted_models[0][1]['accuracy']

        st.info(
            f"**Key Insight:** {best_model} achieves the highest accuracy ({best_acc}%) because "
            f"traditional ML models benefit from CNN-extracted features. However, the CNN-based approach "
            f"is preferred because it processes raw images directly without manual feature engineering, "
            f"scales better to larger datasets, and provides interpretability through Grad-CAM."
        )

        # ── CNN Evaluation Metrics ──

        st.divider()
        st.subheader("CNN Evaluation Metrics")

        cm_path = "results/confusion_matrix.png"
        roc_path = "results/roc_curves.png"

        if os.path.exists(cm_path) and os.path.exists(roc_path):

            col_cm, col_roc = st.columns(2)

            with col_cm:
                st.markdown("**Confusion Matrix**")
                st.image(cm_path, use_container_width=True)
                st.caption(
                    "Each cell shows how many test images of a true class (row) were predicted "
                    "as another class (column). Diagonal = correct predictions."
                )

            with col_roc:
                st.markdown("**ROC / AUC Curves**")
                st.image(roc_path, use_container_width=True)
                st.caption(
                    "ROC curves show the trade-off between True Positive Rate and False Positive Rate "
                    "for each class. AUC closer to 1.0 = better discrimination."
                )

        else:
            st.warning("Evaluation plots not found. Run `python test.py` first to generate them.")

    else:
        st.warning("Model comparison results not found. Run `python compare_models.py` first to generate them.")