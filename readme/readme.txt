# Student Performance Prediction

A web app that predicts a student's final grade.

## Tools
Python, Pandas, scikit-learn, Streamlit

## Data
UCI Student Performance dataset (Maths):
https://archive.ics.uci.edu/dataset/320/student+performance

## Model
Random Forest Regressor

## How to run
pip install pandas scikit-learn streamlit
streamlit run app.py

## Result
With G1 and G2: average error 1.05 marks, R² 0.87
Without G1 and G2: average error 3.45 marks, R² 0.08