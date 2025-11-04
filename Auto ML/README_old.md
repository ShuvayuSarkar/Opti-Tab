

# 🎯 OptiTab - Smart AutoML for Tabular Data

<div align="center">

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-active-success)

**Stop spending weeks on hyperparameter tuning. Let AI do it for you.**

[Quick Start](#-quick-start) • [Live Demo](#-live-dashboard) • [Examples](#-examples)

</div>

---

## 💡 What is OptiTab?

OptiTab is an intelligent AutoML system that automates the entire machine learning pipeline. You give it data, it gives you optimized models - no PhD required.

**Your ML workflow, automated:**
- 🧹 Data cleaning (handles missing values, outliers)
- 🔧 Feature engineering (creates smart combinations automatically)
- 🤖 Algorithm selection (tries XGBoost, CatBoost, LightGBM, Random Forest)
- ⚡ Hyperparameter optimization (uses Optuna's TPE, not random search)
- 📊 Real-time dashboard (watch your model improve live)

---

## 🚀 Quick Start

```bash
# Install
git clone https://github.com/ShuvayuSarkar/OptiTab.git
cd OptiTab
pip install -r requirements.txt
```

**Your first optimized model in 3 lines:**
```python
from automl.automl_alex import AutoMLClassifier

model = AutoMLClassifier()
model.fit(X_train, y_train, timeout=300)  # 5 minutes
predictions = model.predict(X_test)
```

That's it. OptiTab handles data cleaning, feature engineering, model selection, and hyperparameter tuning automatically. ✨

---

## � Live Dashboard

Watch your optimization in real-time with Optuna Dashboard:

```bash
# Terminal 1: Start dashboard
optuna-dashboard sqlite:///db.sqlite3

# Terminal 2: Run optimization
python interview_demo.py
```

Open **http://127.0.0.1:8080** to see:
- Real-time trial progress
- Parameter importance analysis
- Interactive visualizations
- Performance metrics

Like X-ray vision for your ML pipeline. 🔍

---

## 📖 Examples

### Classification
```python
from automl.models import XGBoostClassifier
from automl.data_prepare import DataPrepare

# Auto clean data
dp = DataPrepare()
X_train = dp.fit_transform(X_train)

# Train with optimization
model = XGBoostClassifier()
model.opt(X_train, y_train, timeout=180)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

### Compare Multiple Models
```python
from automl.automl_alex import ModelsReview

review = ModelsReview(type_of_estimator='classifier')
results = review.fit(X_train, y_train, X_test, y_test)
print(results.sort_values('Score', ascending=False))
```

### Regression
```python
from automl.automl_alex import AutoMLRegressor

model = AutoMLRegressor()
model.fit(X_train, y_train, timeout=300)
predictions = model.predict(X_test)
```

### Save & Load for Production
```python
# Save
model.save('production_model')
dp.save('data_cleaner')

# Load
model = XGBoostClassifier().load('production_model')
predictions = model.predict(new_data)
```

---

## 🎯 Why OptiTab?

**Traditional ML workflow:**
- Days of manual hyperparameter tuning
- Trial and error with different algorithms
- Manual cross-validation setup
- No visibility into what's working

**OptiTab workflow:**
- Set timeout (e.g., 5 minutes)
- Let AI try hundreds of configurations
- Watch live dashboard
- Get optimized model automatically

**Real results:** On breast cancer dataset, baseline gets 95.67% accuracy. After 5 minutes of optimization, OptiTab achieves 96.08% - that's +0.41% improvement with zero manual work.

---

## � Key Features

| Feature | Description |
|---------|-------------|
| **Auto Data Cleaning** | Handles missing values, outliers, categorical encoding |
| **Smart Feature Engineering** | Creates interaction terms, polynomial features automatically |
| **Multi-Algorithm** | XGBoost, CatBoost, LightGBM, Random Forest, Linear Models |
| **TPE Optimization** | Learns from each trial (not random search) |
| **Cross-Validation** | Built-in robust evaluation |
| **Live Dashboard** | Real-time Optuna visualization |
| **Production Ready** | Easy save/load for deployment |

---

## 🛠️ Supported Models

| Algorithm | Speed | Best For |
|-----------|-------|----------|
| **XGBoost** | ⚡⚡⚡ | General purpose, tabular data |
| **CatBoost** | ⚡⚡ | Many categorical features |
| **LightGBM** | ⚡⚡⚡⚡ | Large datasets (>10K rows) |
| **Random Forest** | ⚡⚡ | Interpretability needed |
| **Linear Models** | ⚡⚡⚡⚡⚡ | Quick baseline |

---

## � Advanced Usage

**Custom metrics:**
```python
from sklearn.metrics import f1_score
model.opt(X, y, metric=f1_score, timeout=300)
```

**Feature importance:**
```python
importance = model.get_feature_importance(X_train)
importance.head(10).plot(kind='barh')
```

**Optimization history:**
```python
history = model.opt(X, y, timeout=300)
model.plot_opt_history()
```

---

## 🤝 Contributing

Found a bug? Have a feature idea? Contributions welcome!

- 🐛 Report bugs via [Issues](https://github.com/ShuvayuSarkar/OptiTab/issues)
- � Request features
- 🔧 Submit pull requests

---

## 📄 License

MIT License - use it however you want!

---

## 🙏 Credits

Built on [AutoML-Alex](https://github.com/Alex-Lekov/AutoML_Alex) • Powered by [Optuna](https://optuna.org/) • Uses XGBoost, CatBoost, LightGBM

---

<div align="center">

**Made with ❤️ by Shuvayu Sarkar**

⭐ Star this repo if it saves you time! ⭐

[🔗 GitHub](https://github.com/ShuvayuSarkar/OptiTab) • [📧 Contact](https://github.com/ShuvayuSarkar)

</div>
<img width=800 src="https://github.com/Alex-Lekov/AutoML_Alex/blob/develop/examples/img/shema.png" alt="scheme">


# Features

- Automated Data Clean (Auto Clean)
- Automated **Feature Engineering** (Auto FE)
- Smart Hyperparameter Optimization (HPO)
- Feature Generation
- Feature Selection
- Models Selection
- Cross Validation
- Optimization Timelimit and EarlyStoping
- Save and Load (Predict new data)


# Installation

```python
pip install automl-alex
```

# Docs
[DocPage](https://alex-lekov.github.io/AutoML_Alex/)

# 🚀 Examples

Classifier:
```python
from automl_alex import AutoMLClassifier

model = AutoMLClassifier()
model.fit(X_train, y_train, timeout=600)
predicts = model.predict(X_test)
```

Regression:
```python
from automl_alex import AutoMLRegressor

model = AutoMLRegressor()
model.fit(X_train, y_train, timeout=600)
predicts = model.predict(X_test)
```

DataPrepare:
```python
from automl_alex import DataPrepare

de = DataPrepare()
X_train = de.fit_transform(X_train)
X_test = de.transform(X_test)
```

Simple Models Wrapper:
```python
from automl_alex import LightGBMClassifier

model = LightGBMClassifier()
model.fit(X_train, y_train)
predicts = model.predict_proba(X_test)

model.opt(X_train, y_train,
    timeout=600, # optimization time in seconds,
    )
predicts = model.predict_proba(X_test)
```

More examples in the folder ./examples:

- [01_Quick_Start.ipynb](https://github.com/Alex-Lekov/AutoML_Alex/blob/master/examples/01_Quick_Start.ipynb)  [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](http://colab.research.google.com/github/Alex-Lekov/AutoML_Alex/blob/master/examples/01_Quick_Start.ipynb)
- [02_Data_Cleaning_and_Encoding_(DataPrepare).ipynb](https://github.com/Alex-Lekov/AutoML_Alex/blob/master/examples/02_Data_Cleaning_and_Encoding_(DataPrepare).ipynb)  [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](http://colab.research.google.com/github/Alex-Lekov/AutoML_Alex/blob/master/examples/02_Data_Cleaning_and_Encoding_(DataPrepare).ipynb)
- [03_Models.ipynb](https://github.com/Alex-Lekov/AutoML_Alex/blob/master/examples/03_Models.ipynb)  [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](http://colab.research.google.com/github/Alex-Lekov/AutoML_Alex/blob/master/examples/03_Models.ipynb)
- [04_ModelsReview.ipynb](https://github.com/Alex-Lekov/AutoML_Alex/blob/master/examples/04_ModelsReview.ipynb)  [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](http://colab.research.google.com/github/Alex-Lekov/AutoML_Alex/blob/master/examples/04_ModelsReview.ipynb)
- [05_BestSingleModel.ipynb](https://github.com/Alex-Lekov/AutoML_Alex/blob/master/examples/05_BestSingleModel.ipynb)  [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](http://colab.research.google.com/github/Alex-Lekov/AutoML_Alex/blob/master/examples/05_BestSingleModel.ipynb)
- [Production Docker template](https://github.com/Alex-Lekov/AutoML_Alex/blob/master/examples/prod_sample)



# What's inside

It integrates many popular frameworks:
- scikit-learn
- XGBoost
- LightGBM
- CatBoost
- Optuna
- ...


# Works with Features

-   [x] Categorical Features

-   [x] Numerical Features

-   [x] Binary Features

-   [ ] Text

-   [ ] Datetime

-   [ ] Timeseries

-   [ ] Image


# Note

- **With a large dataset, a lot of memory is required!**
Library creates many new features. If you have a large dataset with a large number of features (more than 100), you may need a lot of memory.


# Realtime Dashboard
Works with [optuna-dashboard](https://github.com/optuna/optuna-dashboard)

<img width=800 src="https://github.com/Alex-Lekov/AutoML_Alex/blob/develop/examples/img/dashboard.gif" alt="Dashboard">

Run
```console
$ optuna-dashboard sqlite:///db.sqlite3
```

# Road Map

-   [x] Feature Generation

-   [x] Save/Load and Predict on New Samples

-   [x] Advanced Logging

-   [x] Add opt Pruners

-   [ ] Docs Site

-   [ ] DL Encoders

-   [ ] Add More libs (NNs)

-   [ ] Multiclass Classification

-   [ ] Build pipelines


# Contact

[Telegram Group](https://t.me/automlalex)

