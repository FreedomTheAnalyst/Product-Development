# Importing necessary libraries
import streamlit as st
import joblib
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import re
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import ToktokTokenizer

# Downloading stopwords
nltk.download('stopwords')

# Text normalization
tokenizer = ToktokTokenizer()
stopword_list = nltk.corpus.stopwords.words('english')

def strip_html(text):
    soup = BeautifulSoup(text, "html.parser")
    return soup.get_text()

def remove_special_characters(text):
    pattern = r'[^a-zA-z\s]'
    text = re.sub(pattern, '', text)
    return text

def remove_stopwords(text):
    tokens = tokenizer.tokenize(text)
    tokens = [token.strip() for token in tokens]
    filtered_tokens = [token for token in tokens if token.lower() not in stopword_list]
    filtered_text = ' '.join(filtered_tokens)
    return filtered_text

def normalize_text(text):
    text = strip_html(text)
    text = remove_special_characters(text)
    text = remove_stopwords(text)
    return text

# Load the best model and vectorizer
loaded_model = joblib.load('best_model.pkl')
loaded_vectorizer = joblib.load('best_vectorizer.pkl')

# Displaying a Home page image
st.image('image.jpg', caption='Customer Sentiments', use_column_width=True)

# Title
st.title('Customer Sentiment Analysis in E-commerce')
st.markdown('---')

# Sidebar
st.sidebar.title('Sentiment Analysis')

# User input for testing
user_input = st.sidebar.text_area("Enter your review here:", "Type here...")
normalized_input = normalize_text(user_input)
vectorized_input = loaded_vectorizer.transform([normalized_input])

# Predict sentiment for the user input
if st.sidebar.button('Analyze'):
    prediction = loaded_model.predict(vectorized_input)
    probability = loaded_model.predict_proba(vectorized_input).max() * 100
    
    if prediction[0] == 1:
        st.sidebar.markdown(f'<p style="color:green">Sentiment: Positive ({probability:.2f}%)</p>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown(f'<p style="color:red">Sentiment: Negative ({probability:.2f}%)</p>', unsafe_allow_html=True)

    # Word cloud
    plt.figure(figsize=(10,10))
    WC = WordCloud(width=1000, height=500, max_words=500, min_font_size=5)
    if prediction[0] == 1:
        words = WC.generate(normalized_input)
        plt.title('Word Cloud for Positive Review Words', color='green')
    else:
        words = WC.generate(normalized_input)
        plt.title('Word Cloud for Negative Review Words', color='red')
    plt.imshow(words, interpolation='bilinear')
    plt.axis('off')
    st.pyplot(plt)

# Footer
st.sidebar.markdown('---')
st.sidebar.markdown('Designed By:Freedom')
