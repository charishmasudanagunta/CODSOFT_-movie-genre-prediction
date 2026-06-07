import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("movies.csv")

# Features and labels
X = data["plot"]
y = data["genre"]

# Convert text into numbers
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_tfidf, y)

# Test with a new movie plot
new_plot = [
    "A spaceship crew travels across the galaxy to save humanity."
]

new_plot_tfidf = vectorizer.transform(new_plot)

prediction = model.predict(new_plot_tfidf)

print("Predicted Genre:", prediction[0])