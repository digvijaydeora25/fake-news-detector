"""
Fake News Detector - Streamlit Web App
Fake News Detection Project
"""

import streamlit as st
import pickle
import re

# ---------------------------------------------------
# Page setup
# ---------------------------------------------------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News Detector")
st.write(
    "Paste a news article below and this tool will predict whether it's "
    "**real** or **fake**, using a Random Forest model trained on 44,000+ "
    "labeled news articles."
)

# ---------------------------------------------------
# Load model + vectorizer (cached so it only loads once)
# ---------------------------------------------------
@st.cache_resource
def load_model():
    with open("rf_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_model()

# ---------------------------------------------------
# Same cleaning + stopword removal used during training
# (must match Day 3 / Day 5 exactly, or predictions will be wrong)
# ---------------------------------------------------
stopwords = set([
    "the", "is", "in", "and", "to", "of", "a", "for", "on", "that", "this",
    "with", "as", "was", "were", "are", "be", "been", "by", "at", "an",
    "it", "its", "from", "or", "but", "not", "have", "has", "had", "he",
    "she", "they", "we", "you", "i", "his", "her", "their", "our", "your",
    "which", "who", "what", "when", "where", "will", "would", "can",
    "could", "should", "than", "then", "so", "if", "about", "into",
    "over", "after", "before", "also", "said", "s", "t"
])

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_stopwords(text):
    tokens = text.split()
    tokens = [t for t in tokens if t not in stopwords]
    return ' '.join(tokens)

def preprocess(text):
    text = clean_text(text)
    text = remove_stopwords(text)
    return text

# ---------------------------------------------------
# User input
# ---------------------------------------------------
article_text = st.text_area(
    "Paste article text here:",
    height=250,
    placeholder="Paste the full text of a news article..."
)

if st.button("Check article", type="primary"):
    if not article_text.strip():
        st.warning("Please paste some article text first.")
    else:
        cleaned = preprocess(article_text)

        if cleaned.strip() == "":
            st.warning("After cleaning, no usable text remained. Try a longer article.")
        else:
            X = vectorizer.transform([cleaned])
            prediction = model.predict(X)[0]
            probabilities = model.predict_proba(X)[0]

            fake_prob = probabilities[0] * 100
            real_prob = probabilities[1] * 100

            st.divider()

            if prediction == 1:
                st.success(f"✅ Predicted: **REAL** ({real_prob:.1f}% confidence)")
            else:
                st.error(f"⚠️ Predicted: **FAKE** ({fake_prob:.1f}% confidence)")

            st.write("Confidence breakdown:")
            st.progress(real_prob / 100, text=f"Real: {real_prob:.1f}%")
            st.progress(fake_prob / 100, text=f"Fake: {fake_prob:.1f}%")

st.divider()
st.caption(
    "⚠️ This is a student project demo, not a fact-checking service. "
    "The model was trained on a specific 2016–2017 political news dataset "
    "and may not generalize well to other topics, sources, or time periods."
)
