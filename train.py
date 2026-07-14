import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv('dataset/spam.csv', encoding='latin-1')

# Your columns are 'text' and 'spam'
df = df[['text', 'spam']]
df.columns = ['text', 'label']

# Clean the data
df['text'] = df['text'].astype(str).str.strip()
df = df[df['text'] != '']
df = df.dropna()

print(f"Total rows: {len(df)}")

X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

vectorizer = CountVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

with open('spam_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("Model trained and saved!")