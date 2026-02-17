# Modeling Parental Vaccine Hesitancy Using Machine Learning

This repository contains the dataset, code, and results for the study on predicting parental vaccine hesitancy using supervised machine learning and feature importance analysis. COVID-19 vaccination is used as a case study.

## Structure

data/  
- dataset.xlsx — anonymized survey dataset  

code/  
- run_analysis.py — main script for model training and evaluation  

results/  
- table1_holdout_metrics.csv — hold-out test results  
- table2_cv5_metrics_mean_std.csv — cross-validation results  
- fig1–fig5 — calibration and feature importance figures  

## How to Run

Install requirements:

pip install pandas numpy scikit-learn matplotlib openpyxl python-docx reportlab xgboost

Run:

python code/run_analysis.py

## Data Availability

The anonymized dataset and code are provided for research and reproducibility.
