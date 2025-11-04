#!/usr/bin/env python3
"""
AutoML Alex - Model Comparison Example
This demonstrates how to compare different models using ModelsReview
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Import AutoML Alex
from automl.automl_alex import ModelsReview
from automl.data_prepare import DataPrepare
from automl.models import XGBoostClassifier, CatBoostClassifier

def main():
    print("🔍 AutoML Alex - Model Comparison Example")
    print("=" * 50)
    
    # 1. Load a real dataset
    print("\n1. Loading breast cancer dataset...")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    
    print(f"   Dataset shape: {X.shape}")
    print(f"   Features: {len(X.columns)} numerical features")
    print(f"   Classes: {np.unique(y)} (0=malignant, 1=benign)")
    
    # 2. Split and prepare data
    print("\n2. Preparing data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Clean data
    dp = DataPrepare()
    X_train_clean = dp.fit_transform(X_train)
    X_test_clean = dp.transform(X_test)
    
    print(f"   After cleaning: {X_train_clean.shape}")
    
    # 3. Compare models using ModelsReview
    print("\n3. Comparing different models...")
    print("   This will test multiple algorithms and show their performance")
    
    # Note: We'll use XGBoost and CatBoost since LightGBM has a compatibility issue
    review = ModelsReview(type_of_estimator='classifier')
    
    # Specify models to avoid LightGBM issue
    models_to_test = ['XGBoost', 'CatBoost', 'RandomForest', 'ExtraTrees', 'KNeighbors']
    
    results = review.fit(
        X_train_clean, y_train, 
        X_test_clean, y_test,
        models_names=models_to_test,
        verbose=2
    )
    
    # 4. Display results
    print("\n4. 📊 Model Comparison Results:")
    print("=" * 60)
    results_sorted = results.sort_values('Score', ascending=False)
    
    print(f"{'Rank':<4} {'Model':<15} {'Score':<10} {'Time (sec)':<12}")
    print("-" * 50)
    for idx, (_, row) in enumerate(results_sorted.iterrows(), 1):
        print(f"{idx:<4} {row['Model_Name']:<15} {row['Score']:<10.4f} {row['Time_Fit_Sec']:<12.2f}")
    
    # 5. Test individual models
    print("\n5. 🔬 Testing Individual Models:")
    print("-" * 40)
    
    # XGBoost
    print("\n   Testing XGBoost...")
    xgb_model = XGBoostClassifier(random_state=42)
    xgb_model.fit(X_train_clean, y_train)
    xgb_pred = xgb_model.predict_proba(X_test_clean)
    print(f"   ✅ XGBoost predictions shape: {xgb_pred.shape}")
    
    # CatBoost
    print("\n   Testing CatBoost...")
    cat_model = CatBoostClassifier(random_state=42)
    cat_model.fit(X_train_clean, y_train)
    cat_pred = cat_model.predict_proba(X_test_clean)
    print(f"   ✅ CatBoost predictions shape: {cat_pred.shape}")
    
    # 6. Recommendations
    best_model = results_sorted.iloc[0]
    print(f"\n6. 💡 Recommendations:")
    print(f"   Best performing model: {best_model['Model_Name']}")
    print(f"   Best score: {best_model['Score']:.4f}")
    print(f"   Training time: {best_model['Time_Fit_Sec']:.2f} seconds")
    
    print(f"\n   For production use:")
    print(f"   - If speed matters: Use the fastest model")
    print(f"   - If accuracy matters: Use {best_model['Model_Name']}")
    print(f"   - For interpretability: Consider RandomForest or LinearModel")
    
    print(f"\n🎉 Model comparison completed!")

if __name__ == "__main__":
    main()
