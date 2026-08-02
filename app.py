import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("house.csv")

# -----------------------------
# Train Model
# -----------------------------
X = data[["Area", "Bedrooms", "Bathrooms"]]
y = data["Price"]

model = LinearRegression()
model.fit(X, y)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}
.title {
    text-align:center;
    color:#4CAF50;
    font-size:40px;
    font-weight:bold;
}
.sub {
    text-align:center;
    color:gray;
    font-size:18px;
}
.tech {
    text-align:center;
    background:#1E293B;
    color:white;
    padding:10px;
    border-radius:10px;
    margin-top:10px;
    margin-bottom:20px;
}
.footer{
    text-align:center;
    color:gray;
    margin-top:40px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.markdown("<div class='title'>🏠 House Price Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='sub'>AI & Machine Learning Mini Project</div>", unsafe_allow_html=True)

# -----------------------------
# Technologies Used
# -----------------------------
st.markdown("""
<div class='tech'>
<b>Technologies Used</b><br><br>
🐍 Python &nbsp;&nbsp;|&nbsp;&nbsp;
📊 Pandas &nbsp;&nbsp;|&nbsp;&nbsp;
🤖 Scikit-Learn &nbsp;&nbsp;|&nbsp;&nbsp;
🌐 Streamlit &nbsp;&nbsp;|&nbsp;&nbsp;
💻 VS Code
</div>
""", unsafe_allow_html=True)

# -----------------------------
# User Input
# -----------------------------
area = st.number_input("📐 Area (sq.ft)", min_value=500, value=1500)
bedrooms = st.number_input("🛏 Bedrooms", min_value=1, value=3)
bathrooms = st.number_input("🚿 Bathrooms", min_value=1, value=2)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict House Price"):
    prediction = model.predict([[area, bedrooms, bathrooms]])

    st.success(f"🏡 Estimated House Price: ₹ {prediction[0]:,.2f}")

    st.progress(100)

    st.balloons()

# -----------------------------
# Dataset Preview
# -----------------------------
with st.expander("📂 View Dataset"):
    st.dataframe(data)

# -----------------------------
# Footer
# -----------------------------
st.markdown("""
<hr>
<div class='footer'>
Made with ❤️ by <b>Afrina</b><br>
Final Year B.Sc AI & ML Student
</div>
""", unsafe_allow_html=True)
