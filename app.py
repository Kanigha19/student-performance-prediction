import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Load the data (this file uses ; between columns)
data = pd.read_csv("student-mat.csv", sep=";")


# 2. Train a model and check how good it is
def train(columns):
    X = data[columns]
    y = data["G3"]  # final grade, from 0 to 20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(random_state=42)
    model.fit(X_train, y_train)
    guess = model.predict(X_test)
    return model, mean_absolute_error(y_test, guess), r2_score(y_test, guess)


basic = ["studytime", "failures", "absences"]
model, error, r2 = train(basic + ["G1", "G2"])
_, error_basic, r2_basic = train(basic)

# 3. Web page
st.title("Student Performance Prediction")

studytime = st.slider("Study time (1 = low, 4 = high)", 1, 4, 2)
failures = st.slider("Past class failures", 0, 3, 0)
absences = st.number_input("Days absent", 0, 93, 4)
g1 = st.slider("First period grade (G1)", 0, 20, 10)
g2 = st.slider("Second period grade (G2)", 0, 20, 10)

if st.button("Predict"):
    student = pd.DataFrame(
        [[studytime, failures, absences, g1, g2]],
        columns=basic + ["G1", "G2"],
    )
    score = model.predict(student)[0]
    st.subheader(f"Predicted final grade: {score:.1f} / 20")
    if score >= 10:
        st.success("Result: Pass")
    else:
        st.error("Result: Fail")

# 4. Show model quality
st.write("### How good is the model?")
st.write(f"With G1 and G2: average error {error:.2f} marks, R² {r2:.2f}")
st.write(f"Without G1 and G2: average error {error_basic:.2f} marks, R² {r2_basic:.2f}")
