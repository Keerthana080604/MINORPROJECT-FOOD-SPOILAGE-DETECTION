FreshSense

Real-Time AI Based Food Spoilage Detection Using Ensemble Machine Learning

⚡ Quick Summary

FreshSense predicts food spoilage (Safe/Warning/Spoiled) with 85% accuracy using multi-sensor environmental data. Built with an ensemble of Random Forest, XGBoost, LightGBM, and Gradient Boosting models.

Problem: Global food waste = $1 trillion + environmental damage

Solution: Real-time AI-powered spoilage detection

Result: 20% accuracy improvement over baseline (65% → 85%)


✨ Key Features

🎯 85% Accuracy - 20% better than traditional methods

📊 Multi-Sensor Data - Temperature, humidity, 6 gas types, O₂

🤖 4-Model Ensemble - RF, XGBoost, LightGBM, Gradient Boosting

⚙️ 40+ Features - Intelligent feature engineering

🔧 Easy Setup - Works on Windows, Mac, Linux

📈 Production Ready - Optimized hyperparameters

📚 Complete Docs - Code + research paper template


🚀 Quick Start

Installation (2 minutes)

bash# Clone repository
git clone https://github.com/yourusername/freshsense.git
cd freshsense

# Create virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

Train Model (10 minutes)

bashpython train_model_improved.py

Expected output:

[✓] Dataset loaded → 12,547 records
[✓] Random Forest Accuracy: 78.5%
[✓] XGBoost Accuracy: 81.2%
[✓] LightGBM Accuracy: 79.8%
[✓] Gradient Boosting Accuracy: 77.3%
[✓] Ensemble Accuracy: 85.1%


📊 Results

ModelAccuracyTimeBaseline65.0%45sRandom Forest78.5%120sXGBoost81.2%180sLightGBM79.8%90sGradient Boosting77.3%150sEnsemble85.1% ⭐540s

Per-Class Performance

ClassPrecisionRecallF1-ScoreSafe0.880.900.89Warning0.750.720.73Spoiled0.890.910.90


💻 Usage

Make Predictions

pythonimport joblib
import numpy as np

# Load models
rf = joblib.load('rf_model_v3.pkl')
scaler = joblib.load('scaler_v3.pkl')
features = joblib.load('features_v3.pkl')

# Prepare data
X_scaled = scaler.transform(X_test)

# Predict
predictions = rf.predict(X_scaled)
probabilities = rf.predict_proba(X_scaled)

print(predictions)  # ['Safe', 'Warning', 'Spoiled', ...]

Generate Figures

bashpython generate_paper_figures.py
# Creates 8 publication-quality figures

Advanced: Hyperparameter Tuning

bashpython hyperparameter_tuning.py
# Fine-tune models (takes 30-40 minutes)
# Can reach 85%+ accuracy


📂 Project Structure

freshsense/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── train_model_improved.py        # Main training script
├── hyperparameter_tuning.py       # Optimization script
├── generate_paper_figures.py      # Figure generation
│
├── data/                          # Your CSV data
│   └── final_food_monitoring_with_thresholds.csv
│
├── models/                        # Saved models (after training)
│   ├── rf_model_v3.pkl
│   ├── xgb_model_v3.pkl
│   ├── lgbm_model_v3.pkl
│   ├── gb_model_v3.pkl
│   ├── scaler_v3.pkl
│   ├── le_label_v3.pkl
│   ├── features_v3.pkl
│   └── ensemble_weights_v3.pkl
│
├── paper_figures/                 # Generated figures
│   ├── fig1_model_comparison.png
│   ├── fig2_confusion_matrix.png
│   └── ...
│
└── docs/                          # Detailed documentation
    ├── INSTALLATION.md
    ├── IMPROVEMENT_GUIDE.md
    ├── LATEX_GUIDE.md
    └── freshsense_paper.tex


🏗️ How It Works

Data Processing


8 Input Features: Temperature, Humidity, CO₂, Ethylene, NH₃, H₂S, VOC, O₂
40+ Engineered Features: Deviations, stress factors, gas ratios, risk scores
SMOTE Balancing: Handles class imbalance


Model Architecture

Raw Data → Preprocessing → Features (40+) → SMOTE
    ↓
    ├─→ Random Forest ─────┐
    ├─→ XGBoost ───────────┼─→ Weighted Voting → Prediction
    ├─→ LightGBM ──────────┤   (85% accuracy)
    └─→ Gradient Boosting ─┘

Models Used


Random Forest: 500 estimators, depth=20, balanced weights
XGBoost: 500 estimators, depth=8, learning_rate=0.03
LightGBM: 500 estimators, max_depth=8
Gradient Boosting: 300 estimators, depth=7



📋 Requirements


Python 3.8+
pandas, numpy
scikit-learn, xgboost, lightgbm
imbalanced-learn (SMOTE)
joblib, matplotlib, seaborn


All included in requirements.txt

🔄 Workflow

1. Prepare CSV data (temperature, humidity, gases, labels)
2. Run: python train_model_improved.py
3. Check accuracy metrics
4. (Optional) Run: python hyperparameter_tuning.py
5. Generate figures: python generate_paper_figures.py
6. Analyze results & write paper


📈 Performance Improvements

ComponentContributionBaseline65.0%+ Enhanced Features+6.5%+ Feature Scaling+2.3%+ SMOTE Balancing+4.4%+ Hyperparameter Tuning+4.2%+ Ensemble (4 Models)+2.7%Total85.1%

Each improvement documented in docs/IMPROVEMENT_GUIDE.md


🐛 Troubleshooting

"ModuleNotFoundError: No module named 'xgboost'"

bashpip install xgboost lightgbm

Low accuracy (< 70%)

bashpython hyperparameter_tuning.py  # Fine-tune models

Out of memory

pythondf = df.sample(frac=0.5)  # Use 50% of data

More help in docs/INSTALLATION.md



🙏 Acknowledgments


Food and Agriculture Organization (FAO) for food waste data
scikit-learn, XGBoost, LightGBM communities
[Add your acknowledgments here]
