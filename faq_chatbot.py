# FAQ Chatbot - Minimal Version
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import string

# Download NLTK data (run once)
nltk.download('punkt')
nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words('english'))

# Preprocess text
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    return " ".join(tokens)

# FAQs
faqs = [
    {"question": "How can I order food?", "answer": "Select a restaurant and add items to your cart."},
    {"question": "What payment methods are accepted?", "answer": "We accept cards and digital wallets."},
    {"question": "How do I track my order?", "answer": "Go to 'Orders' and click 'Track'."},
    {"question": "Can I cancel my order?", "answer": "Yes, cancel within 5 minutes of ordering."}
]

# Preprocess FAQ questions
for faq in faqs:
    faq["processed"] = preprocess(faq["question"])

# TF-IDF vectorization
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform([faq["processed"] for faq in faqs])

# Get response function
def get_response(user_question):
    user_proc = preprocess(user_question)
    user_vec = vectorizer.transform([user_proc])
    sim = cosine_similarity(user_vec, tfidf_matrix)
    idx = sim.argmax()
    return faqs[idx]["answer"]

# Simple chat loop
print("FAQ Chatbot (type 'exit' to quit)")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Chatbot: Goodbye!")
        break
    print("Chatbot:", get_response(user_input))
