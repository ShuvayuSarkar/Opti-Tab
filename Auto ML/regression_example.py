#!/usr/bin/env python3
"""
AutoML Alex - Regression Example
This demonstrates how to use AutoML Alex for regression tasks
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Import AutoML Alex
from automl.automl_alex import AutoMLRegressor
from automl.data_prepare import DataPrepare

def main():
    print("📈 AutoML Alex - Regression Example")
    print("=" * 50)
    
    # 1. Create sample regression dataset
    print("\n1. Creating sample regression dataset...")
    X, y = make_regression(
        n_samples=1000,
        n_features=15,
        n_informative=10,
        noise=0.1,
        random_state=42
    )
    
    # Convert to DataFrame
    feature_names = [f'feature_{i}' for i in range(15)]
    X = pd.DataFrame(X, columns=feature_names)
    
    # Add categorical features
    X['category'] = np.random.choice(['A', 'B', 'C', 'D'], size=1000)
    
    # Add some missing values
    missing_mask = np.random.random(1000) < 0.03
    X.loc[missing_mask, 'feature_0'] = np.nan
    
    print(f"   Dataset shape: {X.shape}")
    print(f"   Target range: [{y.min():.2f}, {y.max():.2f}]")
    print(f"   Missing values: {X.isnull().sum().sum()}")
    
    # 2. Split data
    print("\n2. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 3. Train AutoML Regressor
    print("\n3. Training AutoML Regressor...")
    print("   This will automatically:")
    print("   - Clean and prepare the data")
    print("   - Try multiple regression algorithms")
    print("   - Optimize hyperparameters")
    print("   - Select the best model")
    
    model = AutoMLRegressor()
    model.fit(X_train, y_train, timeout=180)  # 3 minutes
    
    # 4. Make predictions
    print("\n4. Making predictions...")
    predictions = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)
    
    print(f"   ✅ Results:")
    print(f"      R² Score: {r2:.4f}")
    print(f"      RMSE: {rmse:.4f}")
    print(f"      MSE: {mse:.4f}")
    
    # 5. Show prediction vs actual (first 10 samples)
    print(f"\n5. Sample Predictions vs Actual:")
    print("   Predicted  |  Actual    |  Difference")
    print("   " + "-" * 35)
    for i in range(10):
        diff = abs(predictions[i] - y_test[i])
        print(f"   {predictions[i]:8.2f}   | {y_test[i]:8.2f}   | {diff:8.2f}")
    
    print(f"\n🎉 Regression model trained successfully!")

if __name__ == "__main__":
    main()
