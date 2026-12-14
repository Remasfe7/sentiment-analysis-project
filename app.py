import streamlit as st
import pandas as pd
import joblib
import re
import nltk
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

for package in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']:
    nltk.download(package, quiet=True)

model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

stop_words = set(stopwords.words('english'))
stop_words = stop_words - {'not', 'no', 'nor', 'never'}
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)

st.set_page_config(page_title="Sentiment Analysis", page_icon="💬")

st.title("Smart Sentiment Analysis System")
st.write("Analyze customer reviews using Machine Learning.")

st.header("1. Individual Review Analysis")

review = st.text_area("Enter your customer review:")

if st.button("Analyze Sentiment"):
    if review.strip():
        processed = preprocess_text(review)
        features = vectorizer.transform([processed])
        prediction = model.predict(features)[0]
        st.success(f"Predicted Sentiment: {prediction}")
    else:
        st.warning("Please enter a review.")

st.divider()

st.header("2. Bulk Review Analysis")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    if 'Opinion_Text' in data.columns:
        data['Processed_Text'] = data['Opinion_Text'].apply(preprocess_text)
        features = vectorizer.transform(data['Processed_Text'])
        data['Predicted_Sentiment'] = model.predict(features)

        st.subheader("3. Sentiment Dashboard")

        counts = data['Predicted_Sentiment'].value_counts()

        col1, col2, col3 = st.columns(3)
        col1.metric("Positive", counts.get('Positive', 0))
        col2.metric("Negative", counts.get('Negative', 0))
        col3.metric("Neutral", counts.get('Neutral', 0))

        st.write("Sentiment Percentages")
        st.dataframe(
            (counts / len(data) * 100).round(2).rename("Percentage")
        )

        st.bar_chart(counts)

        st.subheader("Review Analysis Results")
        st.dataframe(data[['Opinion_Text', 'Predicted_Sentiment']])

        csv = data.to_csv(index=False).encode('utf-8-sig')

        st.subheader("4. Download Results")
        st.download_button(
            "Download Results CSV",
            data=csv,
            file_name="sentiment_results.csv",
            mime="text/csv"
        )

    else:
        st.error("CSV file must contain an Opinion_Text column.")
