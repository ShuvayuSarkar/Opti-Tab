#!/usr/bin/env python3
"""
AutoML Alex - Production Template
This template shows how to use AutoML Alex in a production environment
"""

import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import AutoML Alex
from automl.automl_alex import AutoMLClassifier, AutoMLRegressor
from automl.data_prepare import DataPrepare

class ProductionAutoML:
    """Production-ready AutoML wrapper"""
    
    def __init__(self, task_type='classifier', model_dir='./models'):
        """
        Initialize Production AutoML
        
        Args:
            task_type: 'classifier' or 'regressor'
            model_dir: Directory to save models
        """
        self.task_type = task_type
        self.model_dir = model_dir
        self.model = None
        self.data_preparer = None
        self.is_fitted = False
        
        # Create model directory
        os.makedirs(model_dir, exist_ok=True)
        
        # Initialize model based on task type
        if task_type == 'classifier':
            self.model = AutoMLClassifier()
        elif task_type == 'regressor':
            self.model = AutoMLRegressor()
        else:
            raise ValueError("task_type must be 'classifier' or 'regressor'")
    
    def fit(self, X, y, timeout=600, clean_data=True, **kwargs):
        """
        Fit the AutoML model
        
        Args:
            X: Training features (DataFrame)
            y: Training target
            timeout: Training timeout in seconds
            clean_data: Whether to clean data automatically
            **kwargs: Additional parameters for fit()
        """
        print(f"🚀 Starting AutoML training ({self.task_type})")
        print(f"   Dataset shape: {X.shape}")
        print(f"   Training timeout: {timeout} seconds")
        
        start_time = datetime.now()
        
        # Optionally clean data
        if clean_data:
            print("   Cleaning data...")
            self.data_preparer = DataPrepare()
            X_clean = self.data_preparer.fit_transform(X)
            print(f"   After cleaning: {X_clean.shape}")
        else:
            X_clean = X
            
        # Train model
        print("   Training AutoML model...")
        self.model.fit(X_clean, y, timeout=timeout, **kwargs)
        
        self.is_fitted = True
        end_time = datetime.now()
        training_time = (end_time - start_time).total_seconds()
        
        print(f"   ✅ Training completed in {training_time:.1f} seconds")
        return self
    
    def predict(self, X):
        """Make predictions on new data"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
            
        # Clean data if data preparer was used
        if self.data_preparer is not None:
            X_clean = self.data_preparer.transform(X)
        else:
            X_clean = X
            
        return self.model.predict(X_clean)
    
    def save_model(self, model_name=None):
        """Save the trained model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
            
        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"automl_{self.task_type}_{timestamp}"
            
        model_path = os.path.join(self.model_dir, f"{model_name}.pkl")
        
        # Save model and data preparer
        model_data = {
            'model': self.model,
            'data_preparer': self.data_preparer,
            'task_type': self.task_type,
            'timestamp': datetime.now(),
            'is_fitted': self.is_fitted
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
            
        print(f"   💾 Model saved to: {model_path}")
        return model_path
    
    def load_model(self, model_path):
        """Load a saved model"""
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
            
        self.model = model_data['model']
        self.data_preparer = model_data['data_preparer']
        self.task_type = model_data['task_type']
        self.is_fitted = model_data['is_fitted']
        
        print(f"   📂 Model loaded from: {model_path}")
        print(f"   Task type: {self.task_type}")
        print(f"   Saved on: {model_data['timestamp']}")
        return self

def demo_usage():
    """Demonstrate how to use the production template"""
    print("🏭 AutoML Alex - Production Template Demo")
    print("=" * 50)
    
    # Create sample data
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    X['category'] = np.random.choice(['A', 'B', 'C'], size=1000)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 1. Train model
    print("\n1. Training Production Model...")
    automl = ProductionAutoML(task_type='classifier')
    automl.fit(X_train, y_train, timeout=120)  # 2 minutes for demo
    
    # 2. Make predictions
    print("\n2. Making Predictions...")
    predictions = automl.predict(X_test)
    accuracy = (predictions.round() == y_test).mean()
    print(f"   Test accuracy: {accuracy:.4f}")
    
    # 3. Save model
    print("\n3. Saving Model...")
    model_path = automl.save_model("demo_model")
    
    # 4. Load model (simulate production environment)
    print("\n4. Loading Model (Production Simulation)...")
    new_automl = ProductionAutoML(task_type='classifier')
    new_automl.load_model(model_path)
    
    # 5. Predict with loaded model
    new_predictions = new_automl.predict(X_test)
    print(f"   Loaded model accuracy: {(new_predictions.round() == y_test).mean():.4f}")
    
    print("\n🎉 Production template demo completed!")
    print(f"\nModel saved at: {model_path}")
    print("You can now use this model in production!")

if __name__ == "__main__":
    demo_usage()
