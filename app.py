import streamlit as st
import joblib
import random


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    vectorizer = joblib.load("vectorizer.jb")
    model = joblib.load("model_LR.jb")

    return vectorizer, model


try:

    vectorizer, model = load_model()

except Exception as e:

    st.error("❌ Error loading the model.")

    st.write("Make sure these files are present in the same folder as app.py:")

    st.code(
        "vectorizer.jb\n"
        "model_LR.jb"
    )

    st.stop()


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* Main background */

    .stApp {
        background-color: #080d12;
    }


    /* Main container */

    .main .block-container {
        max-width: 1200px;
        padding-top: 35px;
        padding-bottom: 50px;
    }


    /* Sidebar */

    [data-testid="stSidebar"] {
        background-color: #080e14;
        border-right: 1px solid #26323d;
    }


    /* Buttons */

    .stButton > button {
        width: 100%;
        min-height: 48px;
        border-radius: 12px;
        font-weight: 700;
        border: 1px solid #354352;
        background-color: #101820;
        color: #ffffff;
    }


    .stButton > button:hover {
        border-color: #4ade80;
        color: #4ade80;
    }


    /* Primary button */

    button[kind="primary"] {
        background-color: #22c55e !important;
        color: #061009 !important;
        border: none !important;
        font-weight: 800 !important;
    }


    button[kind="primary"]:hover {
        background-color: #4ade80 !important;
        color: #061009 !important;
    }


    /* Text area */

    textarea {
        background-color: #090f15 !important;
        color: white !important;
        border: 1px solid #354352 !important;
        border-radius: 12px !important;
        font-size: 16px !important;
    }


    textarea:focus {
        border-color: #4ade80 !important;
        box-shadow: 0 0 0 1px #4ade80 !important;
    }


    /* Metrics */

    [data-testid="stMetric"] {
        background-color: #0d151d;
        border: 1px solid #2d3a47;
        padding: 18px;
        border-radius: 14px;
    }


    /* Divider */

    hr {
        border-color: #26323d;
    }


    /* Mobile */

    @media (max-width: 768px) {

        h1 {
            font-size: 38px !important;
        }

    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("# 📰")

    st.markdown(
        "## :green[Fake News]\n"
        "## Detector"
    )

    st.caption("Detect the truth. Stay informed.")

    st.divider()

    st.markdown("### 📌 About")

    st.write(
        "This application uses a trained Machine Learning "
        "model to classify news articles as **Real** or **Fake**."
    )

    st.divider()

    st.markdown("### 🛠️ Technologies")

    st.write("🐍 Python")
    st.write("🎈 Streamlit")
    st.write("🤖 Scikit-learn")
    st.write("📦 Joblib")
    st.write("🧠 Machine Learning")

    st.divider()

    st.markdown("### ⚙️ How It Works")

    st.write("**1.** Enter a news article")
    st.write("**2.** Text is converted into features")
    st.write("**3.** ML model analyzes the text")
    st.write("**4.** Prediction is displayed")

    st.divider()

    st.caption(
        "Educational Machine Learning Project"
    )


# ============================================================
# HERO SECTION
# ============================================================

st.markdown(
    "### ✨ AI POWERED • MACHINE LEARNING"
)

st.title("📰 Fake News Detector")

st.markdown(
    "### Detect the truth. Stay informed."
)

st.write(
    "Determine whether a news article is "
    "**🟢 Real** or **🔴 Fake** using Machine Learning."
)

st.caption(
    "Python  •  Streamlit  •  Scikit-learn  •  Logistic Regression"
)

st.divider()


# ============================================================
# NEWS INPUT
# ============================================================

st.markdown("## 📝 Paste News Article")

st.caption(
    "Enter the complete news article below for a more reliable prediction."
)

news = st.text_area(
    "News Article",
    height=240,
    placeholder="Paste or type the news article here...",
    label_visibility="collapsed"
)


# Character counter

col1, col2 = st.columns(2)

with col1:

    st.caption(
        f"📄 {len(news)} characters"
    )

with col2:

    st.caption(
        "💡 More context can improve prediction reliability"
    )


# ============================================================
# EXAMPLE ARTICLES
# ============================================================

st.markdown("## 🧪 Try Example Articles")

col1, col2, col3 = st.columns(3)


with col1:
    if st.button(
        "🟢 Real News Example",
        use_container_width=True
    ):
        st.session_state["example_news"] = """
        WASHINGTON (Reuters) - An ideologically divided U.S. Supreme Court
        on Tuesday handed a win to Republicans in Texas by putting on hold
        rulings that said electoral districts drawn by state lawmakers
        discriminated against minority voters.

        On a 5-4 vote, the court blocked lower court decisions concerning
        congressional and state legislative districts drawn by the
        Republican-controlled Texas legislature.
            
        The court's decision means the lower court rulings will remain on
        hold while the Supreme Court considers Texas' appeal.
        """


with col2:

    if st.button(
        "🔴 Fake News Example",
        use_container_width=True
    ):

        st.session_state["example_news"] = """
        Donald Trump just couldn't wish all Americans a Happy New Year
        and leave it at that. Instead, he had to give a shout out to his
        enemies, haters and the very dishonest fake news media.
        
        Trump's holiday tweets are clearly not presidential. His lack of
        decency won't even allow him to rise above the gutter long enough
        to wish American citizens a happy new year.

        What kind of president sends a New Year's greeting like this
        despicable, petty, infantile gibberish? Only Trump!
        """


with col3:

    if st.button(
        "📝 Sample News",
        use_container_width=True
    ):

        real_news = """
        WASHINGTON (Reuters) - An ideologically divided U.S. Supreme Court
        on Tuesday handed a win to Republicans in Texas by putting on hold
        rulings that said electoral districts drawn by state lawmakers
        discriminated against minority voters.
            
        On a 5-4 vote, the court blocked lower court decisions concerning
        congressional and state legislative districts drawn by the
        Republican-controlled Texas legislature.
            
        The court's decision means the lower court rulings will remain on
        hold while the Supreme Court considers Texas' appeal.
        """

        fake_news = """
        Donald Trump just couldn't wish all Americans a Happy New Year
        and leave it at that. Instead, he had to give a shout out to his
        enemies, haters and the very dishonest fake news media.

        Trump's holiday tweets are clearly not presidential. His lack of
        decency won't even allow him to rise above the gutter long enough
        to wish American citizens a happy new year.

        What kind of president sends a New Year's greeting like this
        despicable, petty, infantile gibberish? Only Trump!
        """

        st.session_state["example_news"] = random.choice(
            [real_news, fake_news]
        )


# ============================================================
# DISPLAY SELECTED EXAMPLE
# ============================================================

if "example_news" in st.session_state:

    news = st.session_state["example_news"]

    st.text_area(
        "Selected Example",
        value=news,
        height=160,
        disabled=True
    )


# ============================================================
# ANALYZE BUTTON
# ============================================================

st.write("")

analyze = st.button(
    "🔍 ANALYZE NEWS",
    type="primary",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if analyze:

    if not news.strip():

        st.warning(
            "⚠️ Please enter a news article before analyzing."
        )

    else:

        with st.spinner(
            "🤖 AI is analyzing the article..."
        ):

            # Convert text into numerical features

            transformed = vectorizer.transform([news])

            # Make prediction

            prediction = model.predict(transformed)

            # Calculate confidence

            confidence = None

            try:

                probabilities = model.predict_proba(
                    transformed
                )

                confidence = max(
                    probabilities[0]
                ) * 100

            except Exception:

                confidence = None


        # ====================================================
        # RESULT
        # ====================================================

        st.divider()

        st.markdown("## 📊 Prediction Result")


        # ====================================================
        # REAL NEWS
        # ====================================================

        if prediction[0] == 1:

            st.success(
                "🛡️ REAL NEWS"
            )

            st.subheader(
                "AI Prediction"
            )

            if confidence is not None:

                st.metric(
                    "Confidence Score",
                    f"{confidence:.1f}%"
                )

                st.progress(
                    int(confidence)
                )

            else:

                st.info(
                    "Confidence score is not available "
                    "for this model."
                )

            st.success(
                "The model predicts that this article "
                "is most likely genuine."
            )

            st.balloons()


        # ====================================================
        # FAKE NEWS
        # ====================================================

        else:

            st.error(
                "⚠️ FAKE NEWS"
            )

            st.subheader(
                "AI Prediction"
            )

            if confidence is not None:

                st.metric(
                    "Confidence Score",
                    f"{confidence:.1f}%"
                )

                st.progress(
                    int(confidence)
                )

            else:

                st.info(
                    "Confidence score is not available "
                    "for this model."
                )

            st.warning(
                "The model predicts that this article may "
                "contain misleading or false information."
            )


# ============================================================
# DISCLAIMER
# ============================================================

st.divider()

st.info(
    "ℹ️ **Disclaimer:** This tool is designed for educational "
    "and demonstration purposes. AI predictions are not "
    "guaranteed to be accurate. Always verify important "
    "news using multiple reliable sources."
)


# ============================================================
# FEATURES
# ============================================================

st.markdown("## ⚡ Why Use This Detector?")

col1, col2, col3 = st.columns(3)


with col1:

    st.markdown("### 🎯 Machine Learning")

    st.write(
        "Uses a trained classification model "
        "to analyze news articles."
    )


with col2:

    st.markdown("### ⚡ Fast Analysis")

    st.write(
        "Get a prediction within seconds after "
        "submitting an article."
    )


with col3:

    st.markdown("### 🔒 Simple & Private")

    st.write(
        "The article is processed directly by "
        "the application for prediction."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Made with ❤️ using Python & Streamlit"
)

st.caption(
    "Fake News Detection • Machine Learning Project"
)