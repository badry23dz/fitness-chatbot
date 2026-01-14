import re
import string
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# First-time NLTK downloads (safe to run multiple times)
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

# ---------- Preprocessing ----------
def preprocess_text(text: str) -> str:
    # Lowercase
    text = text.lower()

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove punctuation (keep words only)
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove stopwords (you can customize this list)
    stop_words = set(stopwords.words("english"))
    words = word_tokenize(text)
    words = [w for w in words if w not in stop_words and w.isalpha()]

    return " ".join(words)


# ---------- Similarity / Retrieval ----------
def get_most_relevant_sentence(user_query: str, sentences: list[str]) -> str:
    # Preprocess user query and sentences
    cleaned_query = preprocess_text(user_query)

    cleaned_sentences = [preprocess_text(s) for s in sentences]

    # If query becomes empty after cleaning, fallback
    if not cleaned_query.strip():
        return "Try asking with more specific words (example: 'What is the main idea of chapter 1?')."

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([cleaned_query] + 
cleaned_sentences)

    # Compute cosine similarity between query and each sentence
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    best_idx = similarities.argmax()
    best_score = similarities[best_idx]

    # If it's too low, chatbot doesn't know
    if best_score < 0.10:
        return "I’m not sure based on my text file. Try rephrasing your question."

    return sentences[best_idx]


# ---------- Chatbot ----------
def chatbot(user_query: str, knowledge_text: str) -> str:
    # Split into sentences from the original text
    sentences = sent_tokenize(knowledge_text)

    if not sentences:
        return "Your text file seems empty. Please add content to knowledge.txt."

    return get_most_relevant_sentence(user_query, sentences)


# ---------- Streamlit App ----------
def main():
    st.set_page_config(page_title="My Text-File Chatbot", page_icon="🤖")
    st.title("🤖 My Text-File Chatbot")
    st.write("This chatbot answers using the most relevant sentence found in **knowledge.txt**.")

    # Load the knowledge base
    try:
        with open("knowledge.txt", "r", encoding="utf-8") as f:
            knowledge_text = f.read()
    except FileNotFoundError:
        st.error("❌ I can't find **knowledge.txt** in this folder. Put it next to app.py.")
        st.stop()

    user_query = st.text_input("Ask a question:", placeholder="Type your question here...")

    if st.button("Ask"):
        if not user_query.strip():
            st.warning("Please type a question first.")
        else:
            response = chatbot(user_query, knowledge_text)
            st.markdown("### ✅ Answer")
            st.write(response)

    st.markdown("---")
    st.caption("Tip: Improve answers by adding more text to knowledge.txt and using clear questions.")


if __name__ == "__main__":
    main()

