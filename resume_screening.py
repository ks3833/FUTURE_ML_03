import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("job_descriptions.csv", encoding='latin1')

# Display first rows
print(df.head())

# Display column names
print(df.columns)

# Remove missing values
df = df.dropna()

# Use first text column as input
X = df['skills']

# Use second column as category/label
y = df['Role']

# Convert text into vectors
vectorizer = TfidfVectorizer(stop_words='english')

X_vectorized = vectorizer.fit_transform(X.astype(str))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

# Classification report
print(classification_report(y_test, predictions))

# Test sample resume
sample_resume = [
    "Python Machine Learning SQL Data Analysis"
]

sample_vector = vectorizer.transform(sample_resume)

prediction = model.predict(sample_vector)

print("Predicted Job Category:", prediction[0])