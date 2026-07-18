import streamlit as st
import joblib

# ---------------- Page Configuration ---------------- #
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# ---------------- Custom CSS ---------------- #
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

.title {
    text-align: center;
    font-size: 45px;
    font-weight: bold;
    color: #4CAF50;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #B0B0B0;
    margin-bottom: 30px;
}

.stButton > button {
    width: 100%;
    border-radius: 12px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
    background-color: #4CAF50;
    color: white;
}

.stButton > button:hover {
    background-color: #45a049;
}

.footer {
    text-align: center;
    color: gray;
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Load Model ---------------- #
vectorizer = joblib.load("vectorizer.jb")
model = joblib.load("model_LR.jb")

# ---------------- Header ---------------- #
st.markdown("<div class='title'>📰 Fake News Detector</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Detect whether a news article is <b>Real</b> or <b>Fake</b> using Machine Learning.</div>",
    unsafe_allow_html=True
)

# ---------------- Sidebar ---------------- #
with st.sidebar:
    st.header("📌 About")
    st.write("""
This application predicts whether a news article is **Real** or **Fake**
using a trained Machine Learning model.

**Technology Used**
- Python
- Streamlit
- Scikit-learn
- Joblib
    """)

# ---------------- Input ---------------- #
news = st.text_area(
    "📝 Paste News Article",
    height=220,
    placeholder="Paste the news article here..."
)

# ---------------- Prediction ---------------- #
if st.button("🔍 Analyze News"):

    if news.strip() == "":
        st.warning("⚠ Please enter some news text.")
    else:

        with st.spinner("Analyzing..."):

            transformed = vectorizer.transform([news])
            prediction = model.predict(transformed)

        st.markdown("---")

        if prediction[0] == 1:
            st.success("✅ **Prediction:** REAL NEWS")
            st.balloons()

        else:
            st.error("❌ **Prediction:** FAKE NEWS")

# ---------------- Footer ---------------- #
st.markdown("---")
st.markdown(
    "<div class='footer'>Made with ❤️ by <b>Amaan Ahmed</b></div>",
    unsafe_allow_html=True
)
