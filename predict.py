import pickle

model = pickle.load(open("personality_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))

text = input("Enter text: ")

text_vector = vectorizer.transform([text])

prediction = model.predict(text_vector)

personality = encoder.inverse_transform(prediction)

print("Predicted Personality:", personality[0])
