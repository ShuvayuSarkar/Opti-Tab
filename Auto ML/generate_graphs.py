#!/usr/bin/env python3
"""
AutoML Alex - Graph Generation Demo
This script generates all the main visualizations available in AutoML Alex
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, load_breast_cancer
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Import AutoML Alex components
from automl.automl_alex import ModelsReview
from automl.data_prepare import DataPrepare
from automl.models import XGBoostClassifier, CatBoostClassifier

def create_sample_data():
    """Create sample dataset for demonstration"""
    print("📊 Creating sample dataset...")
    
    # Use real dataset for better demonstration
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    
    print(f"   Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"   Classes: {np.unique(y)} (0=malignant, 1=benign)")
    
    return X, y

def generate_data_visualization(X, y):
    """Generate data exploration plots"""
    print("\n📈 Generating data exploration plots...")
    
    # 1. Feature distribution plot
    plt.figure(figsize=(15, 10))
    
    # Select first 12 features for visualization
    features_to_plot = X.columns[:12]
    
    for i, feature in enumerate(features_to_plot):
        plt.subplot(3, 4, i+1)
        plt.hist(X[feature], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title(f'{feature}', fontsize=10)
        plt.xlabel('Value')
        plt.ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('data_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Data distributions saved as 'data_distributions.png'")
    
    # 2. Correlation heatmap
    plt.figure(figsize=(12, 10))
    correlation_matrix = X.iloc[:, :15].corr()  # First 15 features
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Correlation heatmap saved as 'correlation_heatmap.png'")
    
    # 3. Target distribution
    plt.figure(figsize=(8, 6))
    unique, counts = np.unique(y, return_counts=True)
    plt.pie(counts, labels=['Malignant', 'Benign'], autopct='%1.1f%%', colors=['lightcoral', 'lightblue'])
    plt.title('Target Distribution')
    plt.savefig('target_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Target distribution saved as 'target_distribution.png'")

def generate_model_comparison(X_train, X_test, y_train, y_test):
    """Generate model comparison visualization"""
    print("\n🔬 Generating model comparison plots...")
    
    # Clean data
    dp = DataPrepare(verbose=0)
    X_train_clean = dp.fit_transform(X_train)
    X_test_clean = dp.transform(X_test)
    
    # Run model comparison (avoiding LightGBM due to compatibility issue)
    review = ModelsReview(type_of_estimator='classifier')
    results = review.fit(
        X_train_clean, y_train, 
        X_test_clean, y_test,
        models_names=['XGBoost', 'CatBoost', 'RandomForest', 'ExtraTrees', 'KNeighbors'],
        verbose=0
    )
    
    # Create model comparison plot
    plt.figure(figsize=(12, 8))
    
    # Sort results by score
    results_sorted = results.sort_values('Score', ascending=True)
    
    # Create horizontal bar plot
    plt.barh(results_sorted['Model_Name'], results_sorted['Score'], color='lightgreen', alpha=0.8)
    plt.xlabel('Score (Higher is Better)')
    plt.title('Model Performance Comparison')
    plt.grid(axis='x', alpha=0.3)
    
    # Add score values on bars
    for i, (idx, row) in enumerate(results_sorted.iterrows()):
        plt.text(row['Score'] + 0.001, i, f'{row["Score"]:.4f}', 
                va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Model comparison saved as 'model_comparison.png'")
    
    return results_sorted, X_train_clean, X_test_clean

def generate_optimization_plots(X_train_clean, y_train):
    """Generate hyperparameter optimization plots"""
    print("\n⚙️ Generating optimization plots...")
    
    # Train and optimize XGBoost
    model = XGBoostClassifier(random_state=42)
    print("   Running hyperparameter optimization...")
    history = model.opt(X_train_clean, y_train, timeout=120, verbose=0)
    
    # Optimization history plot
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.index, history['value'], 'b-', linewidth=2)
    plt.xlabel('Iteration')
    plt.ylabel('Score')
    plt.title('Optimization Progress')
    plt.grid(True, alpha=0.3)
    
    # Best score line
    best_score = history['value'].max()
    plt.axhline(y=best_score, color='r', linestyle='--', alpha=0.7, label=f'Best: {best_score:.4f}')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    # Rolling average of last 10 iterations
    rolling_avg = history['value'].rolling(window=10, min_periods=1).mean()
    plt.plot(history.index, rolling_avg, 'g-', linewidth=2, label='Rolling Average (10)')
    plt.plot(history.index, history['value'], 'b.', alpha=0.5, label='Individual Scores')
    plt.xlabel('Iteration')
    plt.ylabel('Score')
    plt.title('Optimization Smoothed')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('optimization_history.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Optimization history saved as 'optimization_history.png'")
    
    return model

def generate_feature_importance_plot(model, X_train_clean, y_train):
    """Generate feature importance visualization"""
    print("\n📊 Generating feature importance plot...")
    
    # Train the model
    model.fit(X_train_clean, y_train)
    
    # Get feature importance
    feature_importance = model.get_feature_importance(X_train_clean)
    
    # Create feature importance plot
    plt.figure(figsize=(12, 8))
    
    # Sort by importance and take top 15
    top_features = feature_importance.sort_values(by='value', ascending=False)[:15]
    
    plt.barh(range(len(top_features)), top_features['value'], color='orange', alpha=0.8)
    plt.yticks(range(len(top_features)), top_features.index)
    plt.xlabel('Importance Score')
    plt.title('Top 15 Most Important Features')
    plt.grid(axis='x', alpha=0.3)
    
    # Add importance values on bars
    for i, value in enumerate(top_features['value']):
        plt.text(value + 0.001, i, f'{value:.3f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Feature importance saved as 'feature_importance.png'")

def generate_summary_dashboard(results):
    """Generate a summary dashboard"""
    print("\n📋 Generating summary dashboard...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('AutoML Alex - Analysis Dashboard', fontsize=16, fontweight='bold')
    
    # 1. Model performance
    ax1 = axes[0, 0]
    results_sorted = results.sort_values('Score', ascending=True)
    bars = ax1.barh(results_sorted['Model_Name'], results_sorted['Score'], color='lightblue', alpha=0.8)
    ax1.set_xlabel('Score')
    ax1.set_title('Model Performance Comparison')
    ax1.grid(axis='x', alpha=0.3)
    
    # Add values on bars
    for bar, score in zip(bars, results_sorted['Score']):
        ax1.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{score:.4f}', va='center', fontweight='bold')
    
    # 2. Training time comparison
    ax2 = axes[0, 1]
    bars2 = ax2.bar(results_sorted['Model_Name'], results_sorted['Time_Fit_Sec'], color='lightgreen', alpha=0.8)
    ax2.set_ylabel('Training Time (seconds)')
    ax2.set_title('Training Time Comparison')
    ax2.tick_params(axis='x', rotation=45)
    
    # Add values on bars
    for bar, time_val in zip(bars2, results_sorted['Time_Fit_Sec']):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{time_val:.2f}s', ha='center', va='bottom', fontweight='bold')
    
    # 3. Score vs Time scatter
    ax3 = axes[1, 0]
    scatter = ax3.scatter(results['Time_Fit_Sec'], results['Score'], 
                         c=results['Score'], cmap='viridis', s=100, alpha=0.8)
    ax3.set_xlabel('Training Time (seconds)')
    ax3.set_ylabel('Score')
    ax3.set_title('Score vs Training Time')
    
    # Add model names as labels
    for _, row in results.iterrows():
        ax3.annotate(row['Model_Name'], (row['Time_Fit_Sec'], row['Score']), 
                    xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    plt.colorbar(scatter, ax=ax3, label='Score')
    
    # 4. Performance summary table
    ax4 = axes[1, 1]
    ax4.axis('tight')
    ax4.axis('off')
    
    # Create summary table
    summary_data = results_sorted[['Model_Name', 'Score', 'Time_Fit_Sec']].round(4)
    summary_data.columns = ['Model', 'Score', 'Time (s)']
    
    table = ax4.table(cellText=summary_data.values,
                     colLabels=summary_data.columns,
                     cellLoc='center',
                     loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    ax4.set_title('Performance Summary', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('dashboard.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Summary dashboard saved as 'dashboard.png'")

def main():
    """Main function to generate all visualizations"""
    print("🎨 AutoML Alex - Graph Generation Demo")
    print("=" * 50)
    
    # Create data
    X, y = create_sample_data()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Generate all visualizations
    generate_data_visualization(X, y)
    results, X_train_clean, X_test_clean = generate_model_comparison(X_train, X_test, y_train, y_test)
    model = generate_optimization_plots(X_train_clean, y_train)
    generate_feature_importance_plot(model, X_train_clean, y_train)
    generate_summary_dashboard(results)
    
    print(f"\n🎉 All visualizations generated successfully!")
    print(f"📁 Generated files:")
    print(f"   • data_distributions.png - Feature distributions")
    print(f"   • correlation_heatmap.png - Feature correlations") 
    print(f"   • target_distribution.png - Class distribution")
    print(f"   • model_comparison.png - Model performance comparison")
    print(f"   • optimization_history.png - Hyperparameter optimization")
    print(f"   • feature_importance.png - Most important features")
    print(f"   • dashboard.png - Complete summary dashboard")
    
    print(f"\n💡 Best performing model: {results.iloc[-1]['Model_Name']} (Score: {results.iloc[-1]['Score']:.4f})")

if __name__ == "__main__":
    main()
