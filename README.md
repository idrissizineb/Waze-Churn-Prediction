#  Waze Churn Prediction

Machine Learning project that predicts whether a **Waze user will churn** (stop using the application) based on usage behavior and historical activity.

This project was developed as part of the course **"Application de l’IA et Projets Transversaux"**.

---
![Python](https://img.shields.io/badge/Python-3.10-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)
![Status](https://img.shields.io/badge/Project-Completed-green)
![Streamlit](https://img.shields.io/badge/App-Streamlit-red)

---

##  Project Overview

User retention is a key challenge for mobile applications.  
Predicting **user churn** allows companies to identify users who are likely to stop using the application and take proactive actions to retain them.

In this project, we use **Machine Learning techniques** to predict whether a user of the **Waze navigation application** is likely to churn based on their previous usage patterns.

---
##  Dataset

The dataset contains information about user activity on the Waze application, including:

- Number of drives
- Total driving duration
- Frequency of app usage
- Days of inactivity
- Driving patterns
- Engagement indicators

These features are used to train a Machine Learning model to classify users as:

- **Churned**
- **Active**

---

##  Methodology

The project follows the main steps of a typical Machine Learning workflow:

- Data preprocessing  
- Feature engineering  
- Data scaling and imputation  
- Model training  
- Model evaluation  
- Model interpretation

---
##  Model

The model used for prediction is: **Balanced Random Forest Classifier**

Why this model?
- Handles imbalanced datasets
- Robust against overfitting
- Performs well on classification problems

The final trained model is saved using **Joblib**.

The main classifier file `best_brf_model.joblib` is **not** included in this repository (large binary). Train with `notebook/Waze_final.ipynb` and save the joblib artifacts into `models/` or `notebook/` as described below.

---
## How to run

### 1. Environment

Use **Python 3.10** (or compatible 3.x). From the project root `Waze-Churn-Prediction/`:

```bash
python -m venv .venv
```

Activate the virtual environment (Windows PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

If anything is missing at runtime (for example when loading the trained model), install **imbalanced-learn** and **joblib** as well:

```bash
pip install imbalanced-learn joblib
```

### 2. Dataset and notebooks

Place the Waze dataset at `data/waze_dataset.csv`. Open `notebook/Waze_final.ipynb` in Jupyter or VS Code, set the kernel to this environment, and run the cells through training. Run the cells that save artifacts with **joblib** (`best_brf_model.joblib`, `imputer.joblib`, `scaler.joblib`).

Copy those three `.joblib` files into either:

- `models/` (recommended), or  
- `notebook/` (if you left them where the notebook saved them)

The Streamlit app searches `models/`, then `notebook/`, then `app/` for these files.

### 3. Streamlit app

From the **project root** (the folder that contains `app/` and `data/`):

```bash
streamlit run app/streamlit_app.py
```

The app opens in your browser (default: [http://localhost:8501](http://localhost:8501)). It expects:

- The three `.joblib` files (see above)
- `data/features.csv`
- `notebook/experiments/notifications_table.csv`

If a file is missing, the error message lists the paths that were checked.
