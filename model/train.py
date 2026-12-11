import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression

df = pd.read_csv("../data.csv")

X = df[
    [
        "experience",
        "skill",
        "education",
        "location",
        "age",
    ]
]

y = df["salary"]

categorical_features = [
    "skill",
    "education",
    "location"
]

numerical_features = [
    "experience",
    "age"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

model.fit(X, y)

joblib.dump(model, "salary_model.pkl")

print("Model trained successfully")