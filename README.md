# 🎯 Twitter Sentiment Analysis App

This project is a **Streamlit-based web app** that performs **sentiment analysis** on tweets or short text using a fine-tuned BERT (MiniLM) model.  
It classifies text into **Positive**, **Negative**, or **Neutral** sentiments and displays results with prediction confidence and a visual chart.

---

## 🧠 Project Overview

This app uses:
- **Sentence Transformer:** `all-MiniLM-L6-v2` for text embeddings  
- **Neural Network Model:** Trained on tweet data for sentiment classification  
- **Streamlit:** For a simple and interactive web interface  

The app allows users to:
- Select example tweets or enter their own text
- Get prediction results with confidence scores
- View a sentiment distribution chart

---

## 🚀 Features

✅ Real-time tweet sentiment classification  
✅ Preprocessed text using spaCy (lemmatization, stopword removal)  
✅ Simple and interactive UI built with Streamlit  
✅ Probability visualization of sentiment categories  

---

## ⚙️ Installation Guide

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/<your-username>/twitter-sentiment-analyzer.git
cd twitter-sentiment-analyzer
2️⃣ Create a Virtual Environment (Recommended)
bash
Copy code
python -m venv venv
venv\Scripts\activate        # For Windows
# OR
source venv/bin/activate     # For macOS/Linux
3️⃣ Install Dependencies
bash
Copy code
pip install -r requirements.txt
If you face issues with TensorFlow or Transformers compatibility:

bash
Copy code
pip install tf-keras
4️⃣ Download NLTK & spaCy Data (if not already)
python
Copy code
import nltk
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')

import spacy
spacy.cli.download("en_core_web_sm")
🧩 Model Files
Make sure the following files are in your project directory:

Copy code
sentiment_classifier_model.h5
label_encoder.pkl
If you can’t upload them to GitHub (too large),
store them on Google Drive or Kaggle and update your README.md with download links.

▶️ Run the App Locally
Once setup is complete, run the Streamlit app:

bash
Copy code
streamlit run app.py
Your browser will open automatically at:

arduino
Copy code
http://localhost:8501
