# 🛡️ FraudShield AI — Credit Card Fraud Detection

> A professional machine learning system for real-time credit card fraud detection, featuring a beautiful dark-themed web dashboard built with Flask and Chart.js.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Model Performance](#model-performance)
- [Installation & Setup](#installation--setup)
- [How to Run](#how-to-run)
- [Dashboard Pages](#dashboard-pages)
- [API Reference](#api-reference)
- [Dataset](#dataset)
- [Author](#author)

---

## 🧠 Overview

FraudShield AI is an end-to-end machine learning project that detects fraudulent credit card transactions using a **tuned Random Forest Classifier** with **SMOTE oversampling** to handle severe class imbalance.

The project is fully wrapped in a professional **web-based GUI dashboard** that allows users to:
- View real-time model performance metrics
- Predict fraud on a single transaction instantly
- Upload and analyze thousands of transactions via CSV batch processing
- Explore model insights through interactive charts

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📊 Live Dashboard | Animated metric cards (Accuracy, AUC, F1, Precision, Recall) |
| 🔍 Single Predictor | Enter 30 transaction features → get instant fraud/legit result with confidence % |
| 📁 Batch Analysis | Drag-and-drop CSV upload → downloadable predictions with summary statistics |
| 📈 Analytics Charts | Feature importance, ROC curve, Confusion matrix (interactive, Chart.js) |
| ℹ️ Model Info | Full hyperparameter table, training pipeline steps, tech stack |
| 🎨 Premium UI | Dark glassmorphism theme, micro-animations, responsive layout |

---

## 📁 Project Structure

```
ML_PROJECT/
│
├── app.py                          # Flask REST API server (main entry point)
│
├── model/
│   ├── train_model.py              # Training pipeline (mirrors notebook logic)
│   ├── rf_model.pkl                # Saved Random Forest model
│   ├── scaler.pkl                  # Saved StandardScaler
│   └── model_stats.json            # Cached metrics & chart data
│
├── templates/
│   └── index.html                  # Single-page web app (SPA)
│
├── static/
│   ├── style.css                   # Premium dark theme CSS
│   └── app.js                      # Frontend logic + Chart.js rendering
│
├── Classification_Test_file.csv    # Unlabeled test transactions (995 rows)
├── creditcard_phase2_last.ipynb    # Original Jupyter notebook
├── Machine Learning Project Report.pdf
└── README.md
```

---

## 🛠️ Tech Stack

### Backend
- **Python 3.x**
- **Flask** — Web framework & REST API
- **scikit-learn** — Random Forest, StandardScaler, metrics
- **imbalanced-learn** — SMOTE oversampling
- **pandas / numpy** — Data manipulation
- **joblib / pickle** — Model serialization

### Frontend
- **HTML5 + Vanilla CSS** — No frameworks, fully custom
- **Vanilla JavaScript** — SPA routing, API calls, drag-and-drop
- **Chart.js** — Interactive charts (ROC, feature importance, confusion matrix)
- **Google Fonts (Inter + JetBrains Mono)** — Professional typography

---

## 🔄 Machine Learning Pipeline

```
Raw Data (creditcard.csv)
        │
        ▼
1. Data Cleaning          ← Drop nulls & duplicates
        │
        ▼
2. Feature Engineering    ← Extract Hour & Day from Time, drop Time column
        │
        ▼
3. Train/Test Split       ← 80% train / 20% test (random_state=42)
        │
        ▼
4. StandardScaler         ← Fit on train, transform both sets
        │
        ▼
5. SMOTE Oversampling     ← Balance classes on training set only
        │
        ▼
6. Random Forest          ← 173 estimators, max_depth=25, tuned hyperparameters
        │
        ▼
7. Evaluation             ← Accuracy, AUC-ROC, Precision, Recall, F1, Confusion Matrix
```

---

## 📊 Model Performance

> *Metrics on held-out 20% test set (original Kaggle dataset)*

| Metric | Value |
|--------|-------|
| **Accuracy** | ~99.9% |
| **ROC AUC** | ~0.98+ |
| **Precision (Fraud)** | High |
| **Recall (Fraud)** | High |
| **F1-Score (Fraud)** | High |

> ⚠️ **Note:** If `creditcard.csv` is not present, the system automatically trains on a synthetic dataset. Retrain with the real dataset for accurate metrics (see setup below).

### Model Hyperparameters

```python
RandomForestClassifier(
    n_estimators     = 173,
    max_depth        = 25,
    max_features     = 'sqrt',
    min_samples_leaf = 2,
    min_samples_split= 6,
    bootstrap        = True,
    random_state     = 42,
    n_jobs           = -1
)
```

---

## ⚙️ Installation & Setup

### 1. Clone / Download the project

```bash
# Navigate to the project folder
cd ML_PROJECT
```

### 2. Install dependencies

```bash
pip install flask flask-cors scikit-learn pandas numpy imbalanced-learn joblib matplotlib seaborn
```

### 3. (Optional but Recommended) Add the real dataset

Place the original **`creditcard.csv`** file (from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)) in the project root folder. Without it, the system runs on synthetic demo data.

### 4. Train the model

```bash
python model/train_model.py
```

This will generate:
- `model/rf_model.pkl` — Trained model
- `model/scaler.pkl` — Fitted scaler
- `model/model_stats.json` — Cached metrics

> You only need to run this **once** (or again after adding `creditcard.csv`).

---

## 🚀 How to Run

```bash
python app.py
```

Then open your browser at:

```
http://localhost:5000
```

The app will automatically train the model on first launch if `rf_model.pkl` is not found.

---

## 🖥️ Dashboard Pages

### 1. 📊 Dashboard
- Animated stat cards: Accuracy, AUC, Precision, Recall, F1
- Mini confusion matrix chart
- Quick action buttons to navigate to other pages

### 2. 🔍 Single Transaction Predictor
- Input form with all 30 features (Time, V1–V28, Amount)
- **"Load Fraud Sample"** and **"Load Legitimate Sample"** buttons for quick testing
- Real-time prediction with:
  - Verdict card (FRAUD 🚨 / LEGITIMATE ✅)
  - Confidence percentage
  - Probability bars for both classes

### 3. 📁 Batch CSV Analysis
- Drag-and-drop or click-to-upload CSV interface
- Accepts files with columns: `Time, V1–V28, Amount`
- Returns:
  - Summary cards (Total, Legitimate, Fraud count, Fraud rate %)
  - Downloadable `fraud_predictions.csv` with added `Predicted_Class`, `Fraud_Probability_%`, and `Label` columns

### 4. 📈 Analytics & Charts
- **Feature Importance** — Top 15 most influential features (horizontal bar chart)
- **ROC Curve** — With AUC score and random classifier baseline
- **Confusion Matrix** — TN, FP, FN, TP breakdown

### 5. ℹ️ Model Information
- Full hyperparameter table
- Step-by-step training pipeline diagram
- Dataset overview
- Technology stack

---

## 🔌 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serve the dashboard SPA |
| `GET` | `/api/model-stats` | Returns accuracy, AUC, precision, recall, F1 |
| `POST` | `/api/predict/single` | JSON body with features → `{label, confidence, proba_legit, proba_fraud}` |
| `POST` | `/api/predict/batch` | CSV file upload → returns result CSV |
| `GET` | `/api/charts/feature-importance` | Top 15 feature importance values |
| `GET` | `/api/charts/roc` | ROC curve FPR/TPR data + AUC |
| `GET` | `/api/charts/confusion-matrix` | 2×2 confusion matrix values |

### Single Prediction Example

```bash
curl -X POST http://localhost:5000/api/predict/single \
  -H "Content-Type: application/json" \
  -d '{"Time": 85285, "V1": -6.71, "V2": 3.92, ..., "Amount": 252.92}'
```

**Response:**
```json
{
  "label": 1,
  "label_text": "FRAUD",
  "confidence": 94.5,
  "proba_legit": 5.5,
  "proba_fraud": 94.5
}
```

---

## 📦 Dataset

**Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| Property | Value |
|----------|-------|
| Total transactions | 284,807 |
| Fraudulent | 492 (~0.17%) |
| Features | V1–V28 (PCA transformed), Time, Amount |
| Target | Class (0 = Legitimate, 1 = Fraud) |
| Time period | 2 days of European cardholder transactions (Sept 2013) |

> **Privacy Note:** The features V1–V28 are the result of PCA transformation to protect sensitive cardholder information. Only `Time` and `Amount` are original features.

---

## 👤 Author

**Machine Learning Project**  
Credit Card Fraud Detection — Phase 2  
*Random Forest with SMOTE Oversampling*

---

## 📄 License

This project is for educational purposes. The dataset is provided by the Machine Learning Group at ULB (Université Libre de Bruxelles).
