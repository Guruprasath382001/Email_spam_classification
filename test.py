import string
import pickle

import nltk

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download stopwords
nltk.download('stopwords')

# -----------------------------
# Load Saved Model
# -----------------------------
model = pickle.load(open('spam_model.pkl', 'rb'))

vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# -----------------------------
# Preprocessing Setup
# -----------------------------
stemmer = PorterStemmer()

stopwords_set = set(stopwords.words('english'))

# -----------------------------
# Function to Predict Spam
# -----------------------------
def predict_email(email):

    # Convert lowercase
    email = email.lower()

    # Remove punctuation
    email = email.translate(str.maketrans('', '', string.punctuation))

    # Split words
    email = email.split()

    # Remove stopwords + stemming
    email = [
        stemmer.stem(word)
        for word in email
        if word not in stopwords_set
    ]

    # Join words
    email = " ".join(email)

    # Convert text to vector
    email_vector = vectorizer.transform([email])

    # Prediction
    prediction = model.predict(email_vector)[0]

    if prediction == 1:
        return "SPAM"
    else:
        return "NOT SPAM"


# -----------------------------
# Sample Emails
# -----------------------------
sample_emails = [
    "Congratulations! You won a free iPhone. Click now.",
    "Hey bro, shall we go to movie tomorrow?",
    "Limited offer! Claim your free reward today.",
    "Please send the project report by evening."
]

# -----------------------------
# Test Emails
# -----------------------------
for email in sample_emails:

    result = predict_email(email)

    print("\nEmail:")
    print(email)

    print("Prediction:", result)