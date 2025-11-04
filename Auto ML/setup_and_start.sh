#!/bin/bash

# AutoML Alex - Setup and Getting Started Script

echo "🚀 AutoML Alex - Setup and Getting Started"
echo "=========================================="

# Check if we're in the right directory
if [ ! -f "pyproject.toml" ]; then
    echo "❌ Error: Please run this script from the AutoML Alex project root directory"
    exit 1
fi

echo ""
echo "📋 Project Information:"
echo "   Project: AutoML Alex"
echo "   Purpose: Automated Machine Learning for Tabular Data"
echo "   Author: Alex-Lekov"
echo "   License: MIT"

echo ""
echo "🔍 Checking Python environment..."

# Check if virtual environment exists
if [ -d "../.venv" ]; then
    echo "   ✅ Virtual environment found: ../.venv"
    PYTHON_CMD="../.venv/bin/python"
else
    echo "   ⚠️  No virtual environment found, using system Python"
    PYTHON_CMD="python3"
fi

# Check Python version
PYTHON_VERSION=$($PYTHON_CMD --version 2>&1)
echo "   Python: $PYTHON_VERSION"

echo ""
echo "📦 Installing/Checking dependencies..."
$PYTHON_CMD -m pip install -e .

echo ""
echo "🧪 Running basic functionality test..."
$PYTHON_CMD -c "
import sys
print('Testing AutoML Alex imports...')
try:
    from automl.automl_alex import AutoMLClassifier, AutoMLRegressor
    from automl.data_prepare import DataPrepare
    print('✅ Core modules imported successfully')
except Exception as e:
    print(f'❌ Import error: {e}')
    sys.exit(1)

print('✅ AutoML Alex is ready to use!')
"

echo ""
echo "🎯 What you can do now:"
echo ""
echo "1. 🚀 Quick Start (Classification):"
echo "   python3 quick_start_example.py"
echo ""
echo "2. 📈 Regression Example:"
echo "   python3 regression_example.py"
echo ""
echo "3. 🔍 Compare Models:"
echo "   python3 model_comparison_example.py"
echo ""
echo "4. 🏭 Production Template:"
echo "   python3 production_template.py"
echo ""
echo "5. 📚 Explore Jupyter Notebooks:"
echo "   cd examples/"
echo "   jupyter notebook"
echo ""
echo "📖 Key Features:"
echo "   ✅ Automated data cleaning and preprocessing"
echo "   ✅ Feature engineering and selection"
echo "   ✅ Multiple ML algorithms (XGBoost, CatBoost, Random Forest, etc.)"
echo "   ✅ Hyperparameter optimization"
echo "   ✅ Cross-validation"
echo "   ✅ Model saving/loading"
echo ""
echo "🔗 Resources:"
echo "   📚 Documentation: https://alex-lekov.github.io/AutoML_Alex/"
echo "   💬 Telegram: https://t.me/automlalex"
echo "   🐙 GitHub: https://github.com/Alex-Lekov/AutoML_Alex"
echo ""
echo "🎉 Setup complete! Happy AutoML-ing!"
