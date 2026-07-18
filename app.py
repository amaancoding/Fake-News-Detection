import joblib
import streamlit as st

vectorization = joblib.load('vectorizer.jb')
modal_LR = joblib.load('model_LR.jb')

st.title("Fake News Detector")
st.subheader("Enter the news title or text below to check if it's real or fake.")

news_input = st.text_area("News Article :", "")

if st.button("Check"):
    if news_input.strip():
        transformed_input = vectorization.transform([news_input])
        prediction = modal_LR.predict(transformed_input)

        if prediction[0] == 1:
            st.success("The news is Real.")
        else:
            st.error("The news is Fake.")
    
    else:
        st.warning("Please enter some text to analyze. ")
        
