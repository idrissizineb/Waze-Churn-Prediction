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
