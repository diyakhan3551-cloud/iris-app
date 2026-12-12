import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(page_title="Iris Flower Predictor", page_icon="🌸", layout="centered")
st.title("🌸 Iris Flower Predictor")
st.write("Phool ki naap enter karo, model batayega ye kon si species he.")


@st.cache_resource
def train_model():
    df = load_iris(as_frame=True).frame.drop_duplicates()
    X = df.drop("target", axis=1)
    X.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    y = df["target"]
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5)),
    ])
    model.fit(X, y)
    return model


model = train_model()
species = ["Setosa", "Versicolor", "Virginica"]

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
    sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1)

with col2:
    petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.3, 0.1)
    petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.3, 0.1)

if st.button("Predict"):
    data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
    )
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0]

    st.success(f"🌼 Species: **{species[prediction]}** "
               f"({probability[prediction] * 100:.1f}% confident)")
    st.bar_chart(pd.DataFrame({"Probability": probability}, index=species))

st.caption("Ye ek practice project he.")
