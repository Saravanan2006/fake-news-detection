# # train_model.py
# import pandas as pd
# import pickle
# import os
# import re
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# # Download dataset
# url = "https://raw.githubusercontent.com/laxmimerit/fake-news-dataset/main/fake_or_real_news.csv"
# df = pd.read_csv(url)

# # Text Cleaning Function
# def clean_text(text):
#     text = re.sub(r'<.*?>', '', text)  # remove HTML tags
#     text = re.sub(r'[^a-zA-Z]', ' ', text)  # keep letters only
#     text = text.lower()
#     return text

# df['text'] = df['text'].apply(clean_text)

# # Split data
# X = df['text']
# y = df['label']
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # TF-IDF Vectorization
# tfidf = TfidfVectorizer(stop_words='english', max_df=0.7)
# X_train_tfidf = tfidf.fit_transform(X_train)
# X_test_tfidf = tfidf.transform(X_test)

# # Model training
# model = MultinomialNB()
# model.fit(X_train_tfidf, y_train)

# # Predictions
# y_pred = model.predict(X_test_tfidf)

# # Evaluation metrics
# acc = accuracy_score(y_test, y_pred)
# prec = precision_score(y_test, y_pred, pos_label='REAL')
# rec = recall_score(y_test, y_pred, pos_label='REAL')
# f1 = f1_score(y_test, y_pred, pos_label='REAL')

# print(f"✅ Accuracy: {acc*100:.2f}%")
# print(f"Precision: {prec:.2f}")
# print(f"Recall: {rec:.2f}")
# print(f"F1 Score: {f1:.2f}")

# # Save model and vectorizer
# os.makedirs("model", exist_ok=True)
# pickle.dump(model, open("model/fake_news_model.pkl", "wb"))
# pickle.dump(tfidf, open("model/tfidf_vectorizer.pkl", "wb"))

# print("📁 Model and TF-IDF Vectorizer saved successfully!")





# train_model.py
import pandas as pd
import re
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load datasets
fake_df = pd.read_csv("data/Fake.csv")
true_df = pd.read_csv("data/True.csv")

# Add labels
fake_df["label"] = "FAKE"
true_df["label"] = "REAL"

# Combine both
df = pd.concat([fake_df, true_df]).reset_index(drop=True)

# Clean text
def clean_text(text):
    text = re.sub(r'<.*?>', '', text)        # Remove HTML
    text = re.sub(r'[^a-zA-Z]', ' ', text)   # Keep only letters
    text = text.lower()                      # Lowercase
    return text

df["text"] = df["text"].apply(clean_text)

# Split data
X = df["text"]
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TF-IDF Vectorizer
tfidf = TfidfVectorizer(stop_words="english", max_df=0.7)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Model training
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, pos_label="REAL")
rec = recall_score(y_test, y_pred, pos_label="REAL")
f1 = f1_score(y_test, y_pred, pos_label="REAL")

print(f"✅ Accuracy: {acc*100:.2f}%")
print(f"Precision: {prec:.2f}")
print(f"Recall: {rec:.2f}")
print(f"F1 Score: {f1:.2f}")

# Save model and vectorizer
os.makedirs("model", exist_ok=True)
pickle.dump(model, open("model/fake_news_model.pkl", "wb"))
pickle.dump(tfidf, open("model/tfidf_vectorizer.pkl", "wb"))

print("📁 Model and Vectorizer saved in /model folder.")
