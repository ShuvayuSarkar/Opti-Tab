#!/usr/bin/env python3
"""
AutoML Alex - Comprehensive Graph Generation Script
This script generates ALL possible visualizations from AutoML Alex
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer, fetch_openml
from sklearn.model_selection import train_test_split
import sklearn.metrics
import warnings
warnings.filterwarnings('ignore')

# Import AutoML Alex
from automl.automl_alex import AutoMLClassifier, ModelsReview, BestSingleModel
from automl.data_prepare import DataPrepare
from automl.models import XGBoostClassifier, CatBoostClassifier, RandomForestClassifier

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 100

print("🎨 AutoML Alex - Comprehensive Graph Generation")
print("=" * 60)

# 1. Load Dataset
print("\n📊 Step 1: Loading and preparing dataset...")
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Data preparation
dp = DataPrepare(verbose=0)
X_train_clean = dp.fit_transform(X_train)
X_test_clean = dp.transform(X_test)

print(f"✅ Dataset prepared: {X_train_clean.shape}")

# ============================================================================
# GRAPH 1: Data Distribution Visualization
# ============================================================================
print("\n📈 Generating Graph 1: Data Distribution Analysis...")
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Data Distribution Analysis', fontsize=16, fontweight='bold')

# Class distribution
axes[0, 0].bar(['Malignant', 'Benign'], [sum(y_train == 0), sum(y_train == 1)], 
               color=['#FF6B6B', '#4ECDC4'])
axes[0, 0].set_title('Class Distribution (Training Set)', fontweight='bold')
axes[0, 0].set_ylabel('Count')
axes[0, 0].grid(True, alpha=0.3)

# Feature statistics
feature_means = X_train.mean().sort_values(ascending=False)[:10]
axes[0, 1].barh(range(len(feature_means)), feature_means.values, color='#95E1D3')
axes[0, 1].set_yticks(range(len(feature_means)))
axes[0, 1].set_yticklabels(feature_means.index, fontsize=8)
axes[0, 1].set_title('Top 10 Features by Mean Value', fontweight='bold')
axes[0, 1].set_xlabel('Mean Value')
axes[0, 1].grid(True, alpha=0.3, axis='x')

# Correlation heatmap (top features)
correlation_matrix = X_train.iloc[:, :10].corr()
im = axes[1, 0].imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
axes[1, 0].set_xticks(range(len(correlation_matrix)))
axes[1, 0].set_yticks(range(len(correlation_matrix)))
axes[1, 0].set_xticklabels(correlation_matrix.columns, rotation=45, ha='right', fontsize=7)
axes[1, 0].set_yticklabels(correlation_matrix.columns, fontsize=7)
axes[1, 0].set_title('Feature Correlation Heatmap (First 10 Features)', fontweight='bold')
plt.colorbar(im, ax=axes[1, 0])

# Data size info
sizes = [X_train.shape[0], X_test.shape[0]]
axes[1, 1].pie(sizes, labels=['Training', 'Test'], autopct='%1.1f%%',
               colors=['#FFD93D', '#6BCB77'], startangle=90)
axes[1, 1].set_title('Train/Test Split Distribution', fontweight='bold')

plt.tight_layout()
plt.savefig('graph_1_data_distribution.png', dpi=300, bbox_inches='tight')
print("✅ Saved: graph_1_data_distribution.png")
plt.close()

# ============================================================================
# GRAPH 2: Model Comparison - ModelsReview
# ============================================================================
print("\n📈 Generating Graph 2: Model Comparison Results...")
review = ModelsReview(type_of_estimator='classifier')
models_to_test = ['XGBoost', 'CatBoost', 'RandomForest', 'ExtraTrees', 'KNeighbors']

print("   Training multiple models for comparison...")
results = review.fit(
    X_train_clean, y_train, 
    X_test_clean, y_test,
    models_names=models_to_test,
    verbose=0
)

results_sorted = results.sort_values('Score', ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Model Comparison Analysis', fontsize=16, fontweight='bold')

# Score comparison
colors_score = plt.cm.viridis(np.linspace(0.3, 0.9, len(results_sorted)))
bars1 = axes[0].barh(results_sorted['Model_Name'], results_sorted['Score'], color=colors_score)
axes[0].set_xlabel('Score (ROC AUC)', fontweight='bold')
axes[0].set_title('Model Performance Comparison', fontweight='bold')
axes[0].grid(True, alpha=0.3, axis='x')
axes[0].set_xlim([results_sorted['Score'].min() - 0.01, 1.0])

# Add value labels on bars
for i, bar in enumerate(bars1):
    width = bar.get_width()
    axes[0].text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:.4f}', ha='left', va='center', fontweight='bold')

# Time comparison
colors_time = plt.cm.plasma(np.linspace(0.3, 0.9, len(results_sorted)))
bars2 = axes[1].barh(results_sorted['Model_Name'], results_sorted['Time_Fit_Sec'], color=colors_time)
axes[1].set_xlabel('Training Time (seconds)', fontweight='bold')
axes[1].set_title('Model Training Time Comparison', fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='x')

# Add value labels on bars
for i, bar in enumerate(bars2):
    width = bar.get_width()
    axes[1].text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:.2f}s', ha='left', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('graph_2_model_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Saved: graph_2_model_comparison.png")
plt.close()

# ============================================================================
# GRAPH 3: Optimization History with XGBoost
# ============================================================================
print("\n📈 Generating Graph 3: Hyperparameter Optimization History...")
print("   Running optimization (this may take a few minutes)...")

xgb_model = XGBoostClassifier(random_state=42)
history = xgb_model.opt(
    X=X_train_clean,
    y=y_train,
    timeout=120,  # 2 minutes optimization
    verbose=0
)

# Check available columns and standardize
print(f"   History columns: {history.columns.tolist()}")
# Rename column if needed
if 'score' in history.columns:
    history = history.rename(columns={'score': 'Score'})
elif 'value' in history.columns:
    history = history.rename(columns={'value': 'Score'})

# Plot optimization history
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Hyperparameter Optimization Analysis (XGBoost)', fontsize=16, fontweight='bold')

# Score over iterations
axes[0, 0].plot(history.index, history['Score'], marker='o', linewidth=2, markersize=4, color='#4ECDC4')
axes[0, 0].axhline(y=history['Score'].max(), color='r', linestyle='--', label=f'Best: {history["Score"].max():.4f}')
axes[0, 0].set_xlabel('Trial Number', fontweight='bold')
axes[0, 0].set_ylabel('Score (ROC AUC)', fontweight='bold')
axes[0, 0].set_title('Optimization Progress', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Best score progression (rolling max)
best_so_far = history['Score'].cummax()
axes[0, 1].plot(history.index, best_so_far, linewidth=2, color='#FF6B6B')
axes[0, 1].fill_between(history.index, best_so_far, alpha=0.3, color='#FF6B6B')
axes[0, 1].set_xlabel('Trial Number', fontweight='bold')
axes[0, 1].set_ylabel('Best Score So Far', fontweight='bold')
axes[0, 1].set_title('Best Score Progression', fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)

# Score distribution
axes[1, 0].hist(history['Score'], bins=20, color='#95E1D3', edgecolor='black', alpha=0.7)
axes[1, 0].axvline(x=history['Score'].mean(), color='r', linestyle='--', linewidth=2, label=f'Mean: {history["Score"].mean():.4f}')
axes[1, 0].set_xlabel('Score', fontweight='bold')
axes[1, 0].set_ylabel('Frequency', fontweight='bold')
axes[1, 0].set_title('Score Distribution Across Trials', fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Top 10 trials
top_10 = history.nlargest(10, 'Score')
axes[1, 1].barh(range(len(top_10)), top_10['Score'].values, color=plt.cm.viridis(np.linspace(0.3, 0.9, 10)))
axes[1, 1].set_yticks(range(len(top_10)))
axes[1, 1].set_yticklabels([f'Trial {i}' for i in top_10.index])
axes[1, 1].set_xlabel('Score', fontweight='bold')
axes[1, 1].set_title('Top 10 Best Trials', fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('graph_3_optimization_history.png', dpi=300, bbox_inches='tight')
print("✅ Saved: graph_3_optimization_history.png")
plt.close()

# ============================================================================
# GRAPH 4: Feature Importance Analysis
# ============================================================================
print("\n📈 Generating Graph 4: Feature Importance Analysis...")

# Train model with optimized parameters and get feature importance
print("   Training model with optimized parameters...")
xgb_model.fit(X_train_clean, y_train)

# Try to get feature importance, fallback to sklearn if needed
try:
    feature_importance = xgb_model.get_feature_importance(X_train_clean)
except:
    # Fallback: use sklearn feature importances
    print("   Using sklearn feature importances...")
    if hasattr(xgb_model, 'model') and hasattr(xgb_model.model, 'feature_importances_'):
        importances = xgb_model.model.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': X_train_clean.columns,
            'value': importances
        }).set_index('feature')

fig, axes = plt.subplots(2, 1, figsize=(14, 10))
fig.suptitle('Feature Importance Analysis', fontsize=16, fontweight='bold')

# Top 20 features
top_features = feature_importance.sort_values(by='value', ascending=False).head(20)
colors_feat = plt.cm.plasma(np.linspace(0.2, 0.9, len(top_features)))
bars = axes[0].barh(range(len(top_features)), top_features['value'].values, color=colors_feat)
axes[0].set_yticks(range(len(top_features)))
axes[0].set_yticklabels(top_features.index, fontsize=9)
axes[0].set_xlabel('Importance Value', fontweight='bold')
axes[0].set_title('Top 20 Most Important Features', fontweight='bold')
axes[0].grid(True, alpha=0.3, axis='x')
axes[0].invert_yaxis()

# Cumulative importance
feature_importance_sorted = feature_importance.sort_values(by='value', ascending=False)
cumsum = (feature_importance_sorted['value'] / feature_importance_sorted['value'].sum()).cumsum()
axes[1].plot(range(len(cumsum)), cumsum.values, linewidth=2, color='#4ECDC4', marker='o', markersize=3)
axes[1].axhline(y=0.8, color='r', linestyle='--', linewidth=2, label='80% Threshold')
axes[1].axhline(y=0.9, color='orange', linestyle='--', linewidth=2, label='90% Threshold')
axes[1].set_xlabel('Number of Features', fontweight='bold')
axes[1].set_ylabel('Cumulative Importance', fontweight='bold')
axes[1].set_title('Cumulative Feature Importance', fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_xlim([0, min(50, len(cumsum))])

plt.tight_layout()
plt.savefig('graph_4_feature_importance.png', dpi=300, bbox_inches='tight')
print("✅ Saved: graph_4_feature_importance.png")
plt.close()

# ============================================================================
# GRAPH 5: Model Performance Metrics
# ============================================================================
print("\n📈 Generating Graph 5: Detailed Performance Metrics...")

# Get predictions
y_pred_proba = xgb_model.predict_proba(X_test_clean)
y_pred = (y_pred_proba > 0.5).astype(int)

# Calculate metrics
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve

cm = confusion_matrix(y_test, y_pred)
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)

fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
fig.suptitle('Model Performance Metrics (XGBoost)', fontsize=16, fontweight='bold')

# Confusion Matrix
ax1 = fig.add_subplot(gs[0, 0])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax1, 
            xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign'])
ax1.set_ylabel('True Label', fontweight='bold')
ax1.set_xlabel('Predicted Label', fontweight='bold')
ax1.set_title('Confusion Matrix', fontweight='bold')

# ROC Curve
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(fpr, tpr, color='#FF6B6B', lw=3, label=f'ROC Curve (AUC = {roc_auc:.4f})')
ax2.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Random Classifier')
ax2.set_xlabel('False Positive Rate', fontweight='bold')
ax2.set_ylabel('True Positive Rate', fontweight='bold')
ax2.set_title('ROC Curve', fontweight='bold')
ax2.legend(loc='lower right')
ax2.grid(True, alpha=0.3)

# Precision-Recall Curve
ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(recall, precision, color='#4ECDC4', lw=3)
ax3.set_xlabel('Recall', fontweight='bold')
ax3.set_ylabel('Precision', fontweight='bold')
ax3.set_title('Precision-Recall Curve', fontweight='bold')
ax3.grid(True, alpha=0.3)

# Metrics Bar Chart
ax4 = fig.add_subplot(gs[1, :])
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

metrics = {
    'Accuracy': accuracy_score(y_test, y_pred),
    'Precision': precision_score(y_test, y_pred),
    'Recall': recall_score(y_test, y_pred),
    'F1-Score': f1_score(y_test, y_pred),
    'ROC AUC': roc_auc
}

bars = ax4.bar(metrics.keys(), metrics.values(), color=['#FF6B6B', '#4ECDC4', '#95E1D3', '#FFD93D', '#6BCB77'])
ax4.set_ylabel('Score', fontweight='bold')
ax4.set_title('Performance Metrics Summary', fontweight='bold')
ax4.set_ylim([0, 1.1])
ax4.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

plt.savefig('graph_5_performance_metrics.png', dpi=300, bbox_inches='tight')
print("✅ Saved: graph_5_performance_metrics.png")
plt.close()

# ============================================================================
# GRAPH 6: Parameter Importance (from optimization)
# ============================================================================
print("\n📈 Generating Graph 6: Parameter Importance Analysis...")

# Use the built-in plot (if available)
try:
    xgb_model.plot_opt_param_importances()
    plt.savefig('graph_6_parameter_importance.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: graph_6_parameter_importance.png")
    plt.close()
except Exception as e:
    print(f"⚠️  Parameter importance plot not available: {e}")

# ============================================================================
# GRAPH 7: Prediction Analysis
# ============================================================================
print("\n📈 Generating Graph 7: Prediction Analysis...")

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Prediction Analysis', fontsize=16, fontweight='bold')

# Prediction probability distribution
axes[0, 0].hist([y_pred_proba[y_test == 0], y_pred_proba[y_test == 1]], 
                bins=30, label=['Malignant', 'Benign'], color=['#FF6B6B', '#4ECDC4'], alpha=0.7)
axes[0, 0].set_xlabel('Predicted Probability', fontweight='bold')
axes[0, 0].set_ylabel('Frequency', fontweight='bold')
axes[0, 0].set_title('Prediction Probability Distribution by True Class', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Correct vs Incorrect predictions
correct = (y_pred == y_test).sum()
incorrect = (y_pred != y_test).sum()
axes[0, 1].pie([correct, incorrect], labels=['Correct', 'Incorrect'], 
               autopct='%1.1f%%', colors=['#6BCB77', '#FF6B6B'], startangle=90)
axes[0, 1].set_title(f'Prediction Accuracy\n({correct}/{len(y_test)} correct)', fontweight='bold')

# Prediction confidence
confidence = np.abs(y_pred_proba - 0.5) * 2  # Convert to 0-1 scale
axes[1, 0].hist(confidence, bins=30, color='#95E1D3', edgecolor='black', alpha=0.7)
axes[1, 0].set_xlabel('Prediction Confidence', fontweight='bold')
axes[1, 0].set_ylabel('Frequency', fontweight='bold')
axes[1, 0].set_title('Prediction Confidence Distribution', fontweight='bold')
axes[1, 0].axvline(x=confidence.mean(), color='r', linestyle='--', linewidth=2, 
                   label=f'Mean: {confidence.mean():.3f}')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Scatter plot of predictions
axes[1, 1].scatter(range(len(y_pred_proba)), y_pred_proba, 
                   c=y_test, cmap='RdYlGn', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
axes[1, 1].axhline(y=0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold')
axes[1, 1].set_xlabel('Sample Index', fontweight='bold')
axes[1, 1].set_ylabel('Predicted Probability', fontweight='bold')
axes[1, 1].set_title('Predicted Probabilities (colored by true class)', fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('graph_7_prediction_analysis.png', dpi=300, bbox_inches='tight')
print("✅ Saved: graph_7_prediction_analysis.png")
plt.close()

# ============================================================================
# Summary Report
# ============================================================================
print("\n" + "=" * 60)
print("🎉 Graph Generation Complete!")
print("=" * 60)
print("\n📁 Generated Files:")
print("   1. graph_1_data_distribution.png - Data analysis and distributions")
print("   2. graph_2_model_comparison.png - Model performance comparison")
print("   3. graph_3_optimization_history.png - Hyperparameter optimization")
print("   4. graph_4_feature_importance.png - Feature importance analysis")
print("   5. graph_5_performance_metrics.png - Detailed performance metrics")
print("   6. graph_6_parameter_importance.png - Parameter importance (if available)")
print("   7. graph_7_prediction_analysis.png - Prediction analysis")

print("\n📊 Model Summary:")
print(f"   Best Model: XGBoost (optimized)")
print(f"   ROC AUC Score: {roc_auc:.4f}")
print(f"   Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"   Total Optimization Trials: {len(history)}")
print(f"   Best Trial Score: {history['Score'].max():.4f}")

print("\n✨ All graphs have been saved to the current directory!")
