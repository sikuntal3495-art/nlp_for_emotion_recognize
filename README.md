# Emotion Recognition Using NLP

## 📌 Project Overview

This project is an NLP-based Emotion Recognition system that predicts the emotion expressed in a given sentence using Machine Learning.

It uses Natural Language Processing techniques to clean and process text data, extract numerical features using Bag of Words, and classify emotions using the Multinomial Naive Bayes algorithm.

## 🚀 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn

## 📂 Project Workflow

1. Load the emotion dataset.
2. Handle missing values.
3. Encode emotion labels.
4. Convert text into lowercase.
5. Remove punctuation.
6. Remove numbers.
7. Remove emojis.
8. Remove stopwords while preserving negation words.
9. Split dataset into training and testing sets.
10. Apply Bag of Words using CountVectorizer.
11. Train the Multinomial Naive Bayes model.
12. Evaluate model performance.
13. Predict emotions from user-input sentences.

## 🧠 Machine Learning Algorithm

**Multinomial Naive Bayes**

Multinomial Naive Bayes is a probabilistic classification algorithm commonly used for text classification tasks.

## 🔍 Feature Extraction

**Bag of Words (CountVectorizer)**

CountVectorizer converts text documents into numerical feature vectors based on word frequencies.

## 📊 Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 87% |
| Macro Precision | 0.86 |
| Macro Recall | 0.76 |
| Macro F1-score
