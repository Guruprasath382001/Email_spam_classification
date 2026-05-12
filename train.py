import string
import pickle

import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report


# Download stopwords
nltk.download('stopwords')

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv('spam_ham_dataset.csv')

# Remove line breaks
df['text'] = df['text'].apply(lambda x: x.replace('\r\n', ' '))

# -----------------------------
# Text Preprocessing
# -----------------------------
stemmer = PorterStemmer()
stopwords_set = set(stopwords.words('english'))

corpus = []

for i in range(len(df)):
    
    # Convert to lowercase
    text = df['text'].iloc[i].lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Split into words
    text = text.split()

    # Remove stopwords + stemming
    text = [
        stemmer.stem(word)
        for word in text
        if word not in stopwords_set
    ]

    # Join words back
    text = " ".join(text)

    corpus.append(text)

# -----------------------------
# Text Vectorization
# -----------------------------
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(corpus).toarray()

# Labels
y = df['label_num']

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Model Training
# -----------------------------
# model = RandomForestClassifier(n_jobs=-1)

model = MultinomialNB()

model.fit(X_train, y_train)

# -----------------------------
# Predictions
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Performance Metrics
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("\n----- MODEL PERFORMANCE -----")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -----------------------------
# Save Model + Vectorizer
# -----------------------------
pickle.dump(model, open('spam_model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))

print("\nModel and Vectorizer saved successfully.")