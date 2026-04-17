from flask import Flask, render_template, request, jsonify
from googletrans import Translator
from bs4 import BeautifulSoup
import requests
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from langdetect import detect
from urllib.parse import urlparse

app = Flask(__name__)

# ==========================
# Load Dataset
# ==========================
dataset_path = 'dataset.csv'
data = pd.read_csv(dataset_path)
data['news'] = data['news'].fillna("")

X = data['news']
y = data['label']

# ==========================
# Split dataset
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================
# Build Model
# ==========================
fake_news_pipeline = Pipeline([
    ('vect', CountVectorizer()),
    ('tfidf', TfidfTransformer()),
    ('clf', LogisticRegression(max_iter=1000))
])

fake_news_pipeline.fit(X_train, y_train)

# ==========================
# Model Evaluation
# ==========================
y_pred = fake_news_pipeline.predict(X_test)

MODEL_ACCURACY = round(accuracy_score(y_test, y_pred) * 100, 2)
MODEL_PRECISION = round(precision_score(y_test, y_pred) * 100, 2)
MODEL_RECALL = round(recall_score(y_test, y_pred) * 100, 2)
MODEL_F1 = round(f1_score(y_test, y_pred) * 100, 2)

# ==========================
# Explainable AI
# ==========================
def get_explanation(text):
    vectorizer = fake_news_pipeline.named_steps['vect']
    classifier = fake_news_pipeline.named_steps['clf']

    feature_names = vectorizer.get_feature_names_out()
    text_vector = vectorizer.transform([text])

    coefs = classifier.coef_[0]
    indices = text_vector.nonzero()[1]

    words = [(feature_names[i], coefs[i]) for i in indices]
    words = sorted(words, key=lambda x: abs(x[1]), reverse=True)[:5]

    explanation = []
    for word, score in words:
        if score > 0:
            explanation.append(f"'{word}' suggests FAKE")
        else:
            explanation.append(f"'{word}' suggests REAL")

    return explanation

# ==========================
# NEW: Full Article Scraper
# ==========================
def get_full_article(url):
    try:
        response = requests.get(url, timeout=5)

        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')

            # Headline
            headline_tag = soup.find('h1')
            headline = headline_tag.text.strip() if headline_tag else ""

            # Paragraphs
            paragraphs = soup.find_all('p')
            article = " ".join([p.text.strip() for p in paragraphs])

            full_text = headline + " " + article

            return headline, full_text

    except:
        return None, None

    return None, None

# ==========================
# NEW: Source Credibility
# ==========================
def check_source(url):
    domain = urlparse(url).netloc.lower()

    trusted = ["bbc.com", "cnn.com", "reuters.com", "nytimes.com", "theguardian.com"]
    suspicious = ["fake", "clickbait", "viral", "buzz"]

    for t in trusted:
        if t in domain:
            return "HIGH (Trusted Source)"

    for s in suspicious:
        if s in domain:
            return "LOW (Suspicious Source)"

    return "MEDIUM (Unknown Source)"

# ==========================
# Routes
# ==========================
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/detect_fake_news', methods=['POST'])
def detect_fake_news():
    try:
        website_url = request.form['website_url']

        if not website_url:
            return jsonify({'error': 'Please enter a valid URL'})

        #  NEW: Get full article
        headline, full_text = get_full_article(website_url)

        if not full_text:
            return jsonify({'error': 'Could not extract content from website'})

        # Language detection
        detected_lang = detect(full_text)

        # Translation
        if detected_lang != 'en':
            translator = Translator()
            translated = translator.translate(full_text, dest='en')
            english_text = translated.text
        else:
            english_text = full_text

        # Prediction
        proba = fake_news_pipeline.predict_proba([english_text])[0]
        predicted_label = fake_news_pipeline.predict([english_text])

        confidence = round(max(proba) * 100, 2)
        real_prob = round(proba[0] * 100, 2)
        fake_prob = round(proba[1] * 100, 2)

        classification = "REAL" if predicted_label[0] == 0 else "FAKE"

        explanation = get_explanation(english_text)

        # Final response
        result = {
            'detected_lang': detected_lang,
            'original_text': headline,
            'translated_headline': english_text[:500],  # limit size
            'classification': classification,
            'confidence': confidence,
            'real_probability': real_prob,
            'fake_probability': fake_prob,
            'accuracy': MODEL_ACCURACY,
            'precision': MODEL_PRECISION,
            'recall': MODEL_RECALL,
            'f1_score': MODEL_F1,
            'explanation': explanation,
            'source_credibility': check_source(website_url)
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)})

# ==========================
# Run App
# ==========================
if __name__ == '__main__':
    app.run(debug=True)