import streamlit as st
import pickle
import numpy as np

# ---------- Page Config ----------
st.set_page_config(
    page_title="Placement Prediction System",
    page_icon="🎓",
    layout="centered"
)

# ---------- Load Model ----------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ---------- Custom CSS ----------
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    # .card {
    #     background-color: #161b22;
    #     padding: 25px;
    #     border-radius: 14px;
    #     box-shadow: 0 8px 24px rgba(0,0,0,0.4);
    #     margin-bottom: 25px;
    # }
    .title {
        text-align: center;
        font-size: 36px;
        font-weight: 700;
        color: #ffffff;
    }
    .subtitle {
        text-align: center;
        color: #9da5b4;
        font-size: 15px;
        margin-bottom: 30px;
    }
    .spacer {
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)


# ---------- Header ----------
st.markdown("<div class='title'>🎓 Student Placement Prediction</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>A machine learning based system to estimate placement likelihood</div>",
    unsafe_allow_html=True
)

# ---------- Input Card ----------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("📥 Enter Student Details")

iq = st.slider(
    "IQ Score",
    min_value=50,
    max_value=200,
    value=100
)

cgpa = st.slider(
    "CGPA",
    min_value=0.0,
    max_value=10.0,
    value=7.0,
    step=0.1
)

st.markdown("</div>", unsafe_allow_html=True)

# ---------- Prediction ----------
if st.button("🔍 Predict Outcome", use_container_width=True):
    input_data = np.array([[cgpa, iq]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1] * 100

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📊 Prediction Result")

    if prediction[0] == 1:
        st.success("The student is **likely to be placed**.")
    else:
        st.warning("The student is **unlikely to be placed**.")

    st.metric(
        label="Placement Probability",
        value=f"{probability:.2f} %"
    )

    st.markdown("</div>", unsafe_allow_html=True)

# ---------- Footer ----------
st.markdown(
    "<p style='text-align:center; color:gray; font-size:13px;'>"
    "Built with Python, Scikit-learn & Streamlit | Logistic Regression Model"
    "</p>",
    unsafe_allow_html=True
)
