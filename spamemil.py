import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("emotion.csv", low_memory=False)

print(data.isnull().sum())

# Column names
print(data.columns)

# Rename label column
data = data.rename(columns={"label": "observation"})

# Remove null values
data = data.dropna(subset=["text", "observation"])

# Emotion mapping
unique = data["observation"].unique()

print("Original Labels:", unique)

# Check whether labels are already numerical
if pd.api.types.is_numeric_dtype(data["observation"]):

    emotion_name = {
        0: "sadness",
        1: "joy",
        2: "love",
        3: "anger",
        4: "fear",
        5: "surprise"
    }

    print("Emotion Mapping:", emotion_name)

else:

    num_emotion = {}
    i = 0

    for emo in unique:
        num_emotion[emo] = i
        i += 1

    emotion_name = {v: k for k, v in num_emotion.items()}

    data["observation"] = data["observation"].map(num_emotion)

    print("Emotion Mapping:", emotion_name)


# Lowercase
data["text"] = data["text"].apply(lambda x: x.lower())

# Remove punctuation
import string

def remove_pun(text):
    return text.translate(str.maketrans('', '', string.punctuation))

data["text"] = data["text"].apply(remove_pun)

# Remove numbers
def num_clean(text):
    new = ""
    for i in text:
        if not i.isdigit():
            new = new + i
    return new

data["text"] = data["text"].apply(num_clean)

# Remove emojis
def remove_emojis(text):
    new = ""
    for i in text:
        if i.isascii():
            new += i
    return new

data["text"] = data["text"].apply(remove_emojis)

# Stopwords
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")

stop_word = set(stopwords.words("english"))

# Preserve negation words
stop_word = stop_word - {"not", "no", "nor"}

def remove_stopwords(text):
    word = word_tokenize(text)
    cleaned = []

    for i in word:
        if i not in stop_word:
            cleaned.append(i)

    return " ".join(cleaned)

data["text"] = data["text"].apply(remove_stopwords)

# Remove empty text
data = data[data["text"].str.strip() != ""]

print(data["observation"].value_counts())

# Input and output
x = data["text"]
y = data["observation"]

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

from sklearn.feature_extraction.text import CountVectorizer

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score, classification_report

# Bag of Words
bag_vectorizer = CountVectorizer()

x_train_bag = bag_vectorizer.fit_transform(x_train)

x_test_bag = bag_vectorizer.transform(x_test)

# Model
nb_model = MultinomialNB()

nb_model.fit(x_train_bag, y_train)

# Prediction
pred_bow = nb_model.predict(x_test_bag)

accu_score = accuracy_score(y_test, pred_bow)

print("Bag of Words Accuracy:", accu_score)

print(classification_report(y_test, pred_bow))

# User Input
text = input("Enter your sentence: ")

text = text.lower()
text = remove_pun(text)
text = num_clean(text)
text = remove_emojis(text)
text = remove_stopwords(text)

text_vector = bag_vectorizer.transform([text])

prediction = nb_model.predict(text_vector)

print("Predicted Emotion:", emotion_name[int(prediction[0])])