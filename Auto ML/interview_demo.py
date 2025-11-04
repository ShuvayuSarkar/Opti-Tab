#!/usr/bin/env python3
"""
AutoML Alex - Interview Demonstration Script
This script demonstrates the complete AutoML workflow with Optuna Dashboard
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import sklearn.metrics
import warnings
warnings.filterwarnings('ignore')

# Import AutoML Alex
from automl.models import XGBoostClassifier, CatBoostClassifier
from automl.data_prepare import DataPrepare

print("=" * 70)
print("🎯 AutoML Alex - Live Interview Demonstration")
print("=" * 70)

# Step 1: Load Dataset
print("\n📊 Step 1: Loading Breast Cancer Dataset")
print("-" * 70)
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print(f"✅ Dataset loaded successfully!")
print(f"   • Samples: {X.shape[0]}")
print(f"   • Features: {X.shape[1]}")
print(f"   • Task: Binary Classification (Malignant vs Benign)")
print(f"   • Class distribution: {np.bincount(y)}")

# Step 2: Data Preparation
print("\n🔧 Step 2: Data Preparation & Feature Engineering")
print("-" * 70)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print("   Applying automated data preparation...")
dp = DataPrepare(verbose=0)
X_train_clean = dp.fit_transform(X_train)
X_test_clean = dp.transform(X_test)

print(f"✅ Data prepared successfully!")
print(f"   • Training samples: {X_train_clean.shape[0]}")
print(f"   • Testing samples: {X_test_clean.shape[0]}")
print(f"   • Engineered features: {X_train_clean.shape[1]} (added {X_train_clean.shape[1] - X.shape[1]} features)")

# Step 3: Model Training (Baseline)
print("\n🤖 Step 3: Training Baseline Model (No Optimization)")
print("-" * 70)
baseline_model = XGBoostClassifier(random_state=42)
baseline_model.fit(X_train_clean, y_train)
baseline_pred = baseline_model.predict_proba(X_test_clean)
baseline_score = sklearn.metrics.roc_auc_score(y_test, baseline_pred)

print(f"✅ Baseline model trained!")
print(f"   • Model: XGBoost (default parameters)")
print(f"   • ROC AUC Score: {baseline_score:.4f}")

# Step 4: Hyperparameter Optimization
print("\n⚡ Step 4: Running Hyperparameter Optimization")
print("-" * 70)
print("   🎯 This will appear in the Optuna Dashboard!")
print("   📊 Open http://127.0.0.1:8080 to watch live optimization")
print()
print("   Configuration:")
print("   • Timeout: 180 seconds (3 minutes)")
print("   • Optimization Algorithm: TPE (Tree-structured Parzen Estimator)")
print("   • Cross-validation: 5-fold")
print("   • Metric: ROC AUC Score")
print()
print("   Starting optimization...")

optimized_model = XGBoostClassifier(random_state=42)
history = optimized_model.opt(
    X=X_train_clean,
    y=y_train,
    timeout=180,  # 3 minutes - good for demo
    verbose=1
)

# Step 5: Evaluate Optimized Model
print("\n📈 Step 5: Evaluating Optimized Model")
print("-" * 70)
optimized_model.fit(X_train_clean, y_train)
optimized_pred = optimized_model.predict_proba(X_test_clean)
optimized_score = sklearn.metrics.roc_auc_score(y_test, optimized_pred)

print(f"✅ Optimized model evaluated!")
print(f"   • ROC AUC Score: {optimized_score:.4f}")
print(f"   • Improvement: {((optimized_score - baseline_score) / baseline_score * 100):+.2f}%")
print(f"   • Total trials: {len(history)}")
print(f"   • Best trial: #{history['value'].idxmax()}")

# Step 6: Results Summary
print("\n🎉 Step 6: Final Results Summary")
print("=" * 70)
print(f"{'Metric':<30} {'Baseline':<15} {'Optimized':<15} {'Improvement':<15}")
print("-" * 70)

# Calculate additional metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

baseline_pred_class = (baseline_pred > 0.5).astype(int)
optimized_pred_class = (optimized_pred > 0.5).astype(int)

metrics = {
    'ROC AUC': (baseline_score, optimized_score),
    'Accuracy': (accuracy_score(y_test, baseline_pred_class), 
                 accuracy_score(y_test, optimized_pred_class)),
    'Precision': (precision_score(y_test, baseline_pred_class), 
                  precision_score(y_test, optimized_pred_class)),
    'Recall': (recall_score(y_test, baseline_pred_class), 
               recall_score(y_test, optimized_pred_class)),
    'F1-Score': (f1_score(y_test, baseline_pred_class), 
                 f1_score(y_test, optimized_pred_class)),
}

for metric_name, (base_val, opt_val) in metrics.items():
    improvement = ((opt_val - base_val) / base_val * 100) if base_val > 0 else 0
    print(f"{metric_name:<30} {base_val:<15.4f} {opt_val:<15.4f} {improvement:+.2f}%")

print("=" * 70)
print("\n📊 Dashboard Information:")
print(f"   • Study stored in: db.sqlite3")
print(f"   • View at: http://127.0.0.1:8080")
print(f"   • Study name: Look for latest XGBoost study")
print(f"   • Number of trials: {len(history)}")
print(f"   • Best value: {history['value'].max():.4f}")

print("\n💡 Key Points to Highlight:")
print("   ✓ Automated feature engineering (increased features from 30 to 60)")
print("   ✓ Hyperparameter optimization using Optuna")
print("   ✓ Real-time monitoring via Optuna Dashboard")
print("   ✓ Cross-validation for robust performance")
print(f"   ✓ Performance improvement: {((optimized_score - baseline_score) / baseline_score * 100):+.2f}%")

print("\n🎬 Demo Complete! Ready for Questions.")
print("=" * 70)
