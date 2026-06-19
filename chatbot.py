#Task:2



import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')

faq_questions = [
    "What is AI?",
    "What is Python?",
    "What is Machine Learning?",
    "What is Data Science?"
]

faq_answers = [
    "AI stands for Artificial Intelligence.",
    "Python is a programming language.",
    "Machine Learning is a branch of AI.",
    "Data Science is extracting insights from data."
]

vectorizer = TfidfVectorizer()

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    corpus = faq_questions + [user_input]

    tfidf = vectorizer.fit_transform(corpus)

    similarity = cosine_similarity(
        tfidf[-1],
        tfidf[:-1]
    )

    index = similarity.argmax()

    print("Bot:", faq_answers[index])