import streamlit as st
import nltk
import spacy
import string
import pandas as pd
import matplotlib.pyplot as plt
import re

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer, LancasterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec

# DOWNLOAD NLTK DATA
# nltk.download("punkt")
# nltk.download("stopwords")

# LOAD SPACY MODEL
nlp = spacy.load("en_core_web_sm")

# STREAMLIT PAGE CONFIG
st.set_page_config(
    page_title="NLP Preprocessing",
    layout="wide"
)

# APP TITLE
st.title("NLP Preprocessing App")
st.write("Tokenization, Text Cleaning, Stemming, Lemmatization, and Bag of Words,TF_IDF,word2Vec")


# USER INPUT
text = st.text_area("Enter text for NLP processing", height=150,
        placeholder="Example: Aman is the HOD of HIT and loves NLP")

# SIDEBAR OPTIONS
option = st.sidebar.radio(
    "Select NLP Technique",
    [
        "Tokenization",
        "Text Cleaning",
        "Stemming",
        "Lemmatization",
        "Bag of Words",
        "TF_IDF",
        "word2Vec"
    ]
)

# PROCESS BUTTON
if st.button("Process Text"):
    if text.strip() == "":
        st.warning("Please enter some text.")

    
    # TOKENIZATION
    elif option == "Tokenization":
        st.subheader("Tokenization Output")
        col1, col2, col3 = st.columns(3)

        # Sentence Tokenization
        with col1:
            st.markdown("### Sentence Tokenization")
            sentences = sent_tokenize(text)
            st.write(sentences)

        # Word Tokenization
        with col2:
            st.markdown("### Word Tokenization")
            words = word_tokenize(text)
            st.write(words)

        # Character Tokenization
        with col3:
            st.markdown("### Character Tokenization")
            characters = list(text)
            st.write(characters)

    
    # TEXT CLEANING
    elif option == "Text Cleaning":
        st.subheader("Text Cleaning Output")

        # Convert text to lowercase
        text_lower = text.lower()

        # Remove punctuation & numbers
        cleaned_text = "".join(ch for ch in text_lower if ch not in string.punctuation and not ch.isdigit())
        # #Remove using regex
        #  cleaned_text=re.sub(r"[^a-z\s]","",text_lower);


        # Remove stopwords using spaCy
        doc = nlp(cleaned_text)
        final_words = [token.text for token in doc if not token.is_stop and token.text.strip() != ""]

        st.markdown("### Original Text")
        st.write(text)

        st.markdown("### Cleaned Text")
        st.write(" ".join(final_words))

    
    # STEMMING
    elif option == "Stemming":
        st.subheader("Stemming Output")

        words = word_tokenize(text)

        porter = PorterStemmer()
        lancaster = LancasterStemmer()

        # Apply stemming
        porter_stem = [porter.stem(word) for word in words]
        lancaster_stem = [lancaster.stem(word) for word in words]

        # Comparison table
        df = pd.DataFrame({
            "Original Word": words,
            "Porter Stemmer": porter_stem,
            "Lancaster Stemmer": lancaster_stem
        })

        st.dataframe(df, use_container_width=True)

    # LEMMATIZATION
    elif option == "Lemmatization":
        st.subheader("Lemmatization using spaCy")

        doc = nlp(text)
        data = [(token.text, token.pos_, token.lemma_) for token in doc]

        df = pd.DataFrame(data, columns=["Word", "POS", "Lemma"])
        st.dataframe(df, use_container_width=True)

    
    # BAG OF WORDS
    elif option == "Bag of Words":
        st.subheader("Bag of Words Representation")

        vectorizer = CountVectorizer()
        X = vectorizer.fit_transform([text])

        vocab = vectorizer.get_feature_names_out()
        freq = X.toarray()[0]

        df = pd.DataFrame({
            "Word": vocab,
            "Frequency": freq
        }).sort_values(by="Frequency", ascending=False)

        st.markdown("### BoW Frequency Table")
        st.dataframe(df, use_container_width=True)

        
        # PIE CHART (TOP-N WORDS)
        st.markdown("### Word Frequency Distribution (Top 10)")

        top_n = 10
        df_top = df.head(top_n)

        fig, ax = plt.subplots()
        ax.pie(
            df_top["Frequency"],
            labels=df_top["Word"],
            autopct="%1.1f%%",
            startangle=90
        )
        ax.axis("equal")  # Makes pie circular

        st.pyplot(fig)

         # TF_IDF
    elif option == "TF_IDF":
        st.subheader("TF_IDF Representation")

        vectorizer = TfidfVectorizer(lowercase=True, stop_words='english')

        X = vectorizer.fit_transform([text])

        feature_names = vectorizer.get_feature_names_out()
        scores = X.toarray()[0]

    # Create clean table
        data = []
        for i, word in enumerate(feature_names):

            score = scores[i]
            if score > 0:
                data.append([word, score])

        df_tfidf = pd.DataFrame(
        data,
        columns=["Word", "TF_IDF Score"]
    ).sort_values(by="TF_IDF Score", ascending=False)

        st.dataframe(df_tfidf, use_container_width=True)       
            
    elif option == "word2Vec":
        st.subheader("word_emb Representation")
        tokens = word_tokenize(text.lower())

    # Word2Vec expects list of sentences
        sentences = [tokens]

    # Train Word2Vec model
        model = Word2Vec(
        sentences,
        vector_size=10,   # small size for display
        window=5,
        min_count=1,
        sg=1              # Skip-Gram
    )

    # Create table data
        data = []
        for word in model.wv.index_to_key:
            vector = model.wv[word]
            data.append([word] + list(vector))

    # Create DataFrame
        columns = ["Word"] + [f"Dim_{i+1}" for i in range(10)]
        df_w2v = pd.DataFrame(data, columns=columns)

        st.dataframe(df_w2v, use_container_width=True)
       



