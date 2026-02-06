import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings("ignore")

# --------------------------------------------------
# App Title
# --------------------------------------------------
st.set_page_config(page_title="Titanic Survival Prediction", page_icon="🚢")
st.title("Titanic Survival Prediction 🚢")

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Titanic-Dataset.csv")
    return df

df = load_data()

# --------------------------------------------------
# Data Preprocessing
# --------------------------------------------------
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

df.drop(
    columns=["PassengerId", "Name", "Ticket", "Cabin", "Fare"],
    inplace=True,
    errors="ignore"
)

df["Family"] = df["SibSp"] + df["Parch"]
df["Sex"] = df["Sex"].map({"male": 1, "female": 0})

le = LabelEncoder()
df["Embarked"] = le.fit_transform(df["Embarked"])

# --------------------------------------------------
# Features & Target
# --------------------------------------------------
X = df[["Pclass", "Sex", "Age", "Family", "Embarked"]]
y = df["Survived"]

# --------------------------------------------------
# Train Model
# --------------------------------------------------
@st.cache_resource
def train_model(X, y):
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    return model

model = train_model(X, y)

# --------------------------------------------------
# Sidebar Inputs
# --------------------------------------------------
st.sidebar.header("Enter Passenger Details")

pclass = st.sidebar.selectbox("Passenger Class", [1, 2, 3])
sex = st.sidebar.selectbox("Gender", ["male", "female"])
age = st.sidebar.slider("Age", 1, 80, 25)
family = st.sidebar.slider("Family Members (SibSp + Parch)", 0, 10, 1)
embarked = st.sidebar.selectbox("Port of Embarkation", ["S", "C", "Q"])

# Encode Inputs
sex = 1 if sex == "male" else 0
embarked_map = {"C": 0, "Q": 1, "S": 2}
embarked = embarked_map[embarked]

# --------------------------------------------------
# Prediction
# --------------------------------------------------
input_data = np.array([[pclass, sex, age, family, embarked]])

if st.button("Predict Survival"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success(f"🎉 Passenger Survived (Probability: {probability:.2f})")
    else:
        st.error(f"❌ Passenger Did Not Survive (Probability: {probability:.2f})")

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
st.caption("🚢 Titanic Survival Prediction using Logistic Regression")
