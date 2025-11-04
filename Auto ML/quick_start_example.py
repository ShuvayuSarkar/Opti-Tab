#!/usr/bin/env python3
"""
AutoML Alex - Quick Start Example
This demonstrates the basic usage of AutoML Alex for classification
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Import AutoML Alex
from automl.automl_alex import AutoMLClassifier
from automl.data_prepare import DataPrepare

def main():
    print("🚀 AutoML Alex - Quick Start Example")
    print("=" * 50)
    
    # 1. Create sample dataset
    print("\n1. Creating sample dataset...")
    X, y = make_classification(
        n_samples=1000, 
        n_features=20, 
        n_informative=15,
        n_redundant=5,
        n_clusters_per_class=1,
        random_state=42
    )
    
    # Convert to DataFrame and add some complexity
    feature_names = [f'feature_{i}' for i in range(20)]
    X = pd.DataFrame(X, columns=feature_names)
    
    # Add categorical features
    X['category_A'] = np.random.choice(['cat1', 'cat2', 'cat3'], size=1000)
    X['category_B'] = np.random.choice(['high', 'medium', 'low'], size=1000)
    
    # Add some missing values to make it realistic
    missing_mask = np.random.random(1000) < 0.05  # 5% missing
    X.loc[missing_mask, 'feature_0'] = np.nan
    
    print(f"   Dataset shape: {X.shape}")
    print(f"   Target classes: {np.unique(y)}")
    print(f"   Missing values: {X.isnull().sum().sum()}")
    
    # 2. Split data
    print("\n2. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train set: {X_train.shape}")
    print(f"   Test set: {X_test.shape}")
    
    # 3. Option A: Manual data preparation + model training
    print("\n3. Option A: Manual Data Preparation + AutoML")
    print("-" * 30)
    
    # Data preparation
    dp = DataPrepare()
    X_train_clean = dp.fit_transform(X_train)
    X_test_clean = dp.transform(X_test)
    
    print(f"   After cleaning: {X_train_clean.shape}")
    
    # Train AutoML model (shorter timeout for demo)
    model = AutoMLClassifier()
    print("   Training AutoML model (this may take a few minutes)...")
    model.fit(X_train_clean, y_train, timeout=120)  # 2 minutes
    
    # Predict
    predictions = model.predict(X_test_clean)
    auc_score = roc_auc_score(y_test, predictions)
    accuracy = accuracy_score(y_test, (predictions > 0.5).astype(int))
    
    print(f"   ✅ Results:")
    print(f"      AUC Score: {auc_score:.4f}")
    print(f"      Accuracy: {accuracy:.4f}")
    
    # 4. Option B: End-to-end AutoML (handles data prep automatically)
    print("\n4. Option B: End-to-End AutoML")
    print("-" * 30)
    
    # AutoML handles everything automatically
    automl = AutoMLClassifier()
    print("   Training end-to-end AutoML (this may take a few minutes)...")
    automl.fit(X_train, y_train, timeout=120)  # 2 minutes
    
    # Predict
    predictions_e2e = automl.predict(X_test)
    auc_score_e2e = roc_auc_score(y_test, predictions_e2e)
    accuracy_e2e = accuracy_score(y_test, (predictions_e2e > 0.5).astype(int))
    
    print(f"   ✅ Results:")
    print(f"      AUC Score: {auc_score_e2e:.4f}")
    print(f"      Accuracy: {accuracy_e2e:.4f}")
    
    print("\n🎉 AutoML Alex is working perfectly!")
    print("\nNext steps:")
    print("1. Try with your own dataset")
    print("2. Increase timeout for better optimization")
    print("3. Check out the Jupyter notebooks in examples/")
    print("4. Explore ModelsReview for model comparison")

if __name__ == "__main__":
    main()
