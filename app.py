import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Load data
df = pd.read_csv("homeprices(1).csv")

# Train model
X = df[['area']]
y = df['price']

model = LinearRegression()
model.fit(X, y)

# UI
st.title("🏠 House Price Prediction App")

area = st.number_input("Enter Area (sq ft)", min_value=0)

if st.button("Predict Price"):
    prediction = model.predict([[area]])
    st.success(f"Estimated Price: ₹ {prediction[0]:,.2f}")
