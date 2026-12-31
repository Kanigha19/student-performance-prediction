# Student Performance Prediction

A web app that predicts a student's final grade using machine learning. It uses study time, past failures, absences and earlier exam grades, and shows whether the student is likely to pass or fail. Data: UCI Student Performance dataset.
## Tools
Python, Pandas, scikit-learn, Streamlit

## How to run
    pip install pandas scikit-learn streamlit
    streamlit run app.py

## Result
With G1 and G2: average error 1.05 marks, R² 0.87
Without G1 and G2: average error  3.45 marks, R² 0.08
