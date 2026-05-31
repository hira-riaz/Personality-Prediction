import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv("mbti_1.csv")
print("Dataset loaded:", df.shape)

# Clean text
def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower().strip()
    return text

df["clean_posts"] = df["posts"].apply(clean_text)
print("Text cleaning done.")

# Visualize distribution
plt.figure(figsize=(10, 5))
df["type"].value_counts().plot(kind="bar", color="steelblue")
plt.title("MBTI Personality Type Distribution")
plt.xlabel("Personality Type")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("screenshots/distribution.png")
plt.show()
print("Distribution chart saved.")

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["clean_posts"])

encoder = LabelEncoder()
y = encoder.fit_transform(df["type"])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", round(accuracy, 2))

# Save model
pickle.dump(model, open("personality_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
pickle.dump(encoder, open("encoder.pkl", "wb"))
print("Model saved successfully.")
