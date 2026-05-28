import streamlit as st
import pickle

model = pickle.load(open('model.pkl', 'rb'))
cv = pickle.load(open('cv.pkl', 'rb'))

st.set_page_config(page_title="Spam Detector")

st.title("Spam Email Detector")
st.write("Check whether a message is spam or not.")
message = st.text_area("Enter your message")

if st.button("predict"):
    data = cv.transform([message]).toarray()
    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("Spam message")
    else:
        st.success("Not spam")

