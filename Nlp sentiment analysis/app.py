import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt


@st.cache_resource
def load_resources():
    bert_model = SentenceTransformer("all-MiniLM-L6-v2")
    classifier = load_model("sentiment_classifier_model.h5")
    label_encoder = joblib.load("label_encoder.pkl")
    return bert_model, classifier, label_encoder

bert_model, model, le = load_resources()


valid_classes = [c for c in le.classes_ if c.lower() != "irrelevant"]
class_indices = [list(le.classes_).index(c) for c in valid_classes]


st.set_page_config(page_title="Twitter Sentiment Analyzer", page_icon="💬", layout="wide")

st.title("💬 Twitter Sentiment Analyzer")
st.write("Analyze tweet sentiment using a BERT-based embedding model and neural classifier.")

# Example tweets
examples = [
    "I love this new phone! The battery life is amazing 🔋",
    "It's okay, not great.",
    "Worst update ever, everything is broken now 😠"
]


text = st.selectbox("📝 Choose a tweet to analyze:", examples)
st.write("Or enter your own tweet below 👇")
custom_text = st.text_area("Custom tweet:", placeholder="Type your tweet here...")



if st.button("Analyze Sentiment"):
    if text.strip() == "":
        st.warning("⚠️ Please select or enter a tweet first.")
    else:
        
        embedding = bert_model.encode([text])
        preds = model.predict(embedding)
        preds = preds[0][class_indices]  
        probs = np.round(preds / np.sum(preds) * 100, 2)
        pred_label = valid_classes[np.argmax(probs)]

       
        color_map = {
            "positive": "🟢",
            "negative": "🔴",
            "neutral": "🟡"
        }
        emoji = color_map.get(pred_label.lower(), "💬")
        st.subheader(f"{emoji} Predicted Sentiment: **{pred_label.upper()}**")

        
        st.write("### Confidence Scores:")
        for label, p in zip(valid_classes, probs):
            st.write(f"- {label.capitalize()}: **{p:.2f}%**")

    
        fig, ax = plt.subplots(figsize=(3, 2))  
        ax.bar(valid_classes, probs, color=["#2ecc71", "#f39c12", "#e74c3c"])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Confidence (%)", fontsize=8)
        ax.set_title("Sentiment Probabilities", fontsize=10)
        plt.xticks(fontsize=8)
        plt.yticks(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)