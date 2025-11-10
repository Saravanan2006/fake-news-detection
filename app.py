
# app.py
# import streamlit as st
# import pickle
# import re

# # Load model and vectorizer
# model = pickle.load(open("model/fake_news_model.pkl", "rb"))
# vectorizer = pickle.load(open("model/tfidf_vectorizer.pkl", "rb"))

# # Text cleaning function
# def clean_text(text):
#     text = re.sub(r'<.*?>', '', text)
#     text = re.sub(r'[^a-zA-Z]', ' ', text)
#     text = text.lower()
#     return text

# # Streamlit UI
# st.set_page_config(page_title="Fake News Detection", page_icon="📰")

# st.title("📰 Fake News Detection System")
# st.write("This AIML project classifies news articles as **Real** or **Fake** using a trained ML model.")

# user_input = st.text_area("Enter News Article Text", height=200, placeholder="Paste or type news content here...")

# if st.button("🔍 Predict"):
#     if user_input.strip() == "":
#         st.warning("⚠️ Please enter some news text to analyze.")
#     else:
#         cleaned_text = clean_text(user_input)
#         input_vector = vectorizer.transform([cleaned_text])
#         prediction = model.predict(input_vector)[0]
        
#         if prediction == "FAKE":
#             st.error("🚨 The news is **Fake!**")
#         else:
#             st.success("✅ The news is **Real!**")

# st.markdown("---")
# st.caption("Developed as an AIML Project | Model: Naive Bayes | Vectorizer: TF-IDF")









# import streamlit as st
# import pickle
# import re
# import string
# from nltk.corpus import stopwords
# import nltk

# # Download stopwords if not present
# nltk.download('stopwords')

# # Load saved model and vectorizer
# model = pickle.load(open("model/fake_news_model.pkl", "rb"))
# vectorizer = pickle.load(open("model/tfidf_vectorizer.pkl", "rb"))

# # Function to clean the input text
# def clean_text(text):
#     text = re.sub(r'<.*?>', '', text)  # Remove HTML
#     text = re.sub(r'http\S+', '', text)  # Remove URLs
#     text = re.sub(r'\d+', '', text)  # Remove digits
#     text = text.translate(str.maketrans('', '', string.punctuation))  # Remove punctuation
#     text = text.lower()  # Lowercase
#     text = ' '.join([word for word in text.split() if word not in stopwords.words('english')])
#     return text

# # Streamlit page setup
# st.set_page_config(page_title="Fake News Detection 🧠", page_icon="📰", layout="centered")

# # Custom style
# st.markdown("""
#     <style>
#         .main {
#             background-color: #f4f7fb;
#             padding: 2rem;
#             border-radius: 15px;
#         }
#         h1 {
#             color: #1f4e79;
#             text-align: center;
#             font-family: 'Trebuchet MS';
#         }
#         .result {
#             text-align: center;
#             font-size: 1.5rem;
#             font-weight: bold;
#             margin-top: 20px;
#             padding: 10px;
#             border-radius: 10px;
#         }
#         .real {
#             background-color: #d4edda;
#             color: #155724;
#         }
#         .fake {
#             background-color: #f8d7da;
#             color: #721c24;
#         }
#     </style>
# """, unsafe_allow_html=True)

# # Title and description
# st.title("🧠 Fake News Detection System")
# st.markdown("### Classify any news article or headline as **Real** or **Fake** using AI")

# # Text area input
# user_input = st.text_area("📰 Enter News Text:", height=200, placeholder="Paste any news article or headline here...")

# # Predict button
# if st.button("🔍 Check News"):
#     if user_input.strip():
#         cleaned = clean_text(user_input)
#         transformed = vectorizer.transform([cleaned])
#         prediction = model.predict(transformed)[0]

#         if prediction == "REAL":
#             st.markdown('<div class="result real">✅ This news seems to be <b>REAL</b>.</div>', unsafe_allow_html=True)
#         else:
#             st.markdown('<div class="result fake">🚨 This news seems to be <b>FAKE</b>.</div>', unsafe_allow_html=True)
#     else:
#         st.warning("⚠️ Please enter some text before checking.")

# # Footer
# st.markdown("---")
# st.caption("Developed by **Your Name | AIML Project 2025** 🧠")







import streamlit as st
import pickle
import re
import string
from nltk.corpus import stopwords
import nltk

# Download stopwords if not available
nltk.download('stopwords')

# Load trained model and vectorizer
model = pickle.load(open("model/fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("model/tfidf_vectorizer.pkl", "rb"))

# ------------------ TEXT CLEANING ------------------
def clean_text(text):
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.lower()
    text = ' '.join([word for word in text.split() if word not in stopwords.words('english')])
    return text

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Fake News Detection AI",
    page_icon="🧠",
    layout="wide"
)

# ------------------ CUSTOM STYLES ------------------
st.markdown("""
    <style>
        body {
            background: linear-gradient(135deg, #1f1c2c, #928dab);
            font-family: 'Poppins', sans-serif;
            color: #ffffff;
        }

        .main-container {
            max-width: 900px;
            margin: 0 auto;
            background: rgba(255, 255, 255, 0.1);
            padding: 2.5rem;
            border-radius: 25px;
            backdrop-filter: blur(15px);
            box-shadow: 0 4px 30px rgba(0,0,0,0.4);
        }

        h1 {
            text-align: center;
            font-size: 2.8rem;
            font-weight: 700;
            color: #ffffff;
            text-shadow: 2px 2px 10px #00000070;
        }

        p {
            text-align: center;
            font-size: 1.1rem;
            color: #e0e0e0;
        }

        textarea {
            border-radius: 15px !important;
            border: none !important;
            background-color: rgba(255,255,255,0.2) !important;
            color: white !important;
            font-size: 1.1rem !important;
            padding: 15px !important;
        }

        .stTextArea label {
            color: #f2f2f2 !important;
            font-weight: bold;
        }

        .button {
            display: block;
            width: 100%;
            background: linear-gradient(90deg, #ff416c, #ff4b2b);
            color: white;
            border: none;
            padding: 0.8rem;
            border-radius: 12px;
            font-size: 1.2rem;
            font-weight: bold;
            cursor: pointer;
            transition: 0.3s ease;
            text-align: center;
        }

        .button:hover {
            background: linear-gradient(90deg, #ff4b2b, #ff416c);
            transform: scale(1.05);
        }

        .result {
            text-align: center;
            padding: 20px;
            margin-top: 20px;
            border-radius: 15px;
            font-size: 1.5rem;
            font-weight: bold;
            animation: fadeIn 1s ease-in-out;
        }

        .real {
            background-color: rgba(40, 167, 69, 0.2);
            border: 2px solid #28a745;
            color: #90ee90;
        }

        .fake {
            background-color: rgba(220, 53, 69, 0.2);
            border: 2px solid #dc3545;
            color: #ff6b81;
        }

        @keyframes fadeIn {
            0% {opacity: 0; transform: scale(0.9);}
            100% {opacity: 1; transform: scale(1);}
        }

        footer {
            text-align: center;
            margin-top: 50px;
            color: #f2f2f2;
            font-size: 0.9rem;
        }
    </style>
""", unsafe_allow_html=True)

# ------------------ HEADER ------------------
st.markdown("<h1>🧠 Fake News Detection AI</h1>", unsafe_allow_html=True)
st.markdown("<p>Analyze any news article and find out instantly if it’s <b>Real</b> or <b>Fake</b>.</p>", unsafe_allow_html=True)

st.markdown("<div class='main-container'>", unsafe_allow_html=True)

# ------------------ USER INPUT ------------------
news_text = st.text_area("📰 Enter News Article or Headline:", height=200, placeholder="Type or paste news content here...")

# ------------------ PREDICTION ------------------
if st.button("🔍 Analyze News", key="predict_btn"):
    if news_text.strip():
        cleaned = clean_text(news_text)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]

        if prediction == "REAL":
            st.markdown("<div class='result real'>✅ This news is likely <b>REAL</b>.</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='result fake'>🚨 This news is likely <b>FAKE</b>.</div>", unsafe_allow_html=True)
    else:
        st.warning("⚠️ Please enter some text before checking.")

st.markdown("</div>", unsafe_allow_html=True)

# ------------------ FOOTER ------------------
st.markdown("<footer>✨ Developed by <b>Saravanan</b> | AIML Project 2025 | Powered by Streamlit</footer>", unsafe_allow_html=True)
 