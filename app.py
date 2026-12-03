from fastapi import FastAPI
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

app = FastAPI()

df = pd.read_csv("set4_heart_disease.csv")
X = df.drop("heart_disease", axis=1)
y = df["heart_disease"]

X = pd.get_dummies(X)
X = X.fillna(0)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression(max_iter=1000)
model.fit(X_scaled, y)

columns = X.columns

@app.get("/")
def home():
    return {"message": "Heart Disease API is running"}

@app.post("/predict")
def predict(data: dict):
    input_df = pd.DataFrame([data])
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=columns, fill_value=0)
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    return {"prediction": int(prediction)}
