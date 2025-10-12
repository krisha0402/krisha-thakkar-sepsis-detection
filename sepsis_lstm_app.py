
# ==============================================================
# Sepsis Detection using Time-Series EHR Data (LSTM Model)
# ==============================================================
# Author: AI & ML in Healthcare Lab
# --------------------------------------------------------------
# This app uses a Long Short-Term Memory (LSTM) model to detect
# sepsis from patient time-series EHR data.
# --------------------------------------------------------------

import os
import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import streamlit as st
import plotly.express as px

# Deep Learning
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------
# 1. PAGE SETUP
# --------------------------------------------------------------
st.set_page_config(page_title="Sepsis Detection (LSTM)", layout="wide")
st.title("🩸 Sepsis Detection using Time-Series EHR Data (LSTM Model)")
st.markdown("""
This interactive dashboard demonstrates how time-series EHR data can be used
to detect **Sepsis** using an **LSTM (Long Short-Term Memory)** neural network.

👉 Upload your dataset or use the sample one to explore training, predictions, and evaluation.
""")

# --------------------------------------------------------------
# 2. DATA UPLOAD / SAMPLE DATA
# --------------------------------------------------------------
st.sidebar.header("⚙️ Data Configuration")

uploaded_file = st.sidebar.file_uploader("Upload EHR CSV File", type=["csv"])
default_dataset_path = "sepsis_Data2.csv"

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Custom dataset loaded successfully.")
elif os.path.exists(default_dataset_path):
    df = pd.read_csv(default_dataset_path)
    st.info("Using built-in sample dataset (sepsis_Data2.csv).")
else:
    st.warning("No dataset found. Please upload a time-series CSV file.")
    st.stop()

st.subheader("📋 Dataset Preview")
st.dataframe(df.head())

# --------------------------------------------------------------
# 3. DATA PREPROCESSING
# --------------------------------------------------------------
st.subheader("🧩 Data Preprocessing")

st.write(f"Shape: {df.shape}")
st.write(f"Columns: {list(df.columns)}")

# Identify columns
patient_col = st.sidebar.selectbox("Select Patient ID Column", options=df.columns)
time_col = st.sidebar.selectbox("Select Time Column", options=df.columns)
target_col = st.sidebar.selectbox("Select Target Column (SepsisLabel)", options=df.columns)

# Drop missing values
df = df.dropna()
st.write(f"After cleaning: {df.shape}")

# Sort and normalize
df = df.sort_values(by=[patient_col, time_col])
feature_cols = [c for c in df.columns if c not in [patient_col, time_col, target_col]]

scaler = StandardScaler()
df[feature_cols] = scaler.fit_transform(df[feature_cols])

# --------------------------------------------------------------
# 4. CREATE TIME-SERIES SEQUENCES
# --------------------------------------------------------------
st.subheader("🧠 Sequence Creation")

seq_len = st.sidebar.slider("Sequence Length (timesteps)", 3, 20, 10)
patients = df[patient_col].unique()

X, y = [], []
for pid in patients:
    temp = df[df[patient_col] == pid]
    values = temp[feature_cols].values
    labels = temp[target_col].values
    for i in range(len(values) - seq_len):
        X.append(values[i:i+seq_len])
        y.append(labels[i+seq_len-1])

X = np.array(X)
y = np.array(y)

st.write(f"Generated sequences: {X.shape}")
unique, counts = np.unique(y, return_counts=True)
st.write("Label distribution:", dict(zip(unique, counts)))

# --------------------------------------------------------------
# 5. TRAIN-TEST SPLIT
# --------------------------------------------------------------
from sklearn.model_selection import train_test_split
test_size = st.sidebar.slider("Test size fraction", 0.1, 0.5, 0.2)
# Safe train-test split with stratify fallback
import pandas as pd

# Ensure y is a pandas Series
y_series = pd.Series(y)

class_counts = y_series.value_counts()
if class_counts.min() < 2:
    st.warning("⚠️ Not enough samples in one of the classes. Proceeding without stratification.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
else:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y_series)

# --------------------------------------------------------------
# 6. LSTM MODEL DEFINITION
# --------------------------------------------------------------
st.subheader("🤖 Model Training — LSTM Neural Network")

learning_rate = st.sidebar.slider("Learning rate", 0.0001, 0.01, 0.001)
epochs = st.sidebar.slider("Epochs", 5, 50, 15)
batch_size = st.sidebar.slider("Batch Size", 16, 128, 32)

model = Sequential([
    LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=False),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(loss="binary_crossentropy", optimizer=Adam(learning_rate), metrics=["accuracy"])

with st.spinner("Training LSTM model..."):
    history = model.fit(X_train, y_train, validation_split=0.2, epochs=epochs, batch_size=batch_size, verbose=0)

st.success("✅ Model trained successfully!")

# --------------------------------------------------------------
# 7. EVALUATION
# --------------------------------------------------------------
st.subheader("📈 Model Evaluation")

fig_acc, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(history.history["accuracy"], label="Train Acc")
ax[0].plot(history.history["val_accuracy"], label="Val Acc")
ax[0].set_title("Accuracy Over Epochs")
ax[0].legend()

ax[1].plot(history.history["loss"], label="Train Loss")
ax[1].plot(history.history["val_loss"], label="Val Loss")
ax[1].set_title("Loss Over Epochs")
ax[1].legend()
st.pyplot(fig_acc)

y_prob = model.predict(X_test).flatten()
y_pred = (y_prob > 0.5).astype(int)

import seaborn as sns
col1, col2 = st.columns(2)
with col1:
    st.text("Classification Report:")
    from sklearn.metrics import classification_report
    st.text(classification_report(y_test, y_pred))
with col2:
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax)
    ax.set_title("Confusion Matrix")
    st.pyplot(fig_cm)

from sklearn.metrics import roc_auc_score, roc_curve
roc_auc = roc_auc_score(y_test, y_prob)
fpr, tpr, _ = roc_curve(y_test, y_prob)
fig_roc, ax = plt.subplots()
ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
ax.plot([0,1], [0,1], "r--")
ax.set_title("ROC Curve")
ax.legend()
st.pyplot(fig_roc)
st.write(f"**ROC-AUC:** {roc_auc:.3f}")

# --------------------------------------------------------------
# 8. FEATURE TREND VISUALIZATION
# --------------------------------------------------------------
st.subheader("📊 Feature Trend Visualization")
selected_feature = st.selectbox("Select Feature to Visualize", options=feature_cols)
trend_df = df.groupby(time_col)[selected_feature].mean().reset_index()
fig_trend = px.line(trend_df, x=time_col, y=selected_feature, title=f"Average {selected_feature} Over Time")
st.plotly_chart(fig_trend, use_container_width=True)

# --------------------------------------------------------------
# 9. DOWNLOAD RESULTS
# --------------------------------------------------------------
st.subheader("💾 Export Results")
results_df = pd.DataFrame({"y_true": y_test, "y_pred": y_pred, "y_prob": y_prob})
csv_buf = io.StringIO()
results_df.to_csv(csv_buf, index=False)
st.download_button("Download Predictions CSV", csv_buf.getvalue(), "lstm_sepsis_predictions.csv", "text/csv")

# --------------------------------------------------------------
# 10. ETHICAL & CLINICAL CONSIDERATIONS
# --------------------------------------------------------------
st.markdown("---")
st.header("🧾 Ethical & Clinical Considerations")
st.markdown("""
- **Interpretability:** LSTM captures complex temporal dependencies but can be opaque. Always supplement with feature analysis or SHAP.
- **Bias & Fairness:** Ensure your training data represents diverse patient populations.
- **Privacy:** All patient data must be anonymized and compliant with HIPAA/GDPR.
- **Clinical Use:** This system assists clinicians — it does not replace medical judgment.
""")
st.markdown("---")
st.caption("Developed for AI & ML in Healthcare Lab — Sepsis Detection Project (LSTM Model)")
