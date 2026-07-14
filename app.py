import os
import pickle
from flask import Flask, render_template, request

app = Flask(__name__)

model = None
vectorizer = None

if os.path.exists('spam_model.pkl') and os.path.exists('vectorizer.pkl'):
    with open('spam_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    pasted_text = ""

    if request.method == 'POST':
        pasted_text = request.form.get('email_content', '').strip()
        if pasted_text and model and vectorizer:
            vectorized_input = vectorizer.transform([pasted_text])
            prediction_code = model.predict(vectorized_input)[0]
            prediction = "SPAM" if prediction_code == 1 else "HAM"

    return render_template('index.html', prediction=prediction, pasted_text=pasted_text)

if __name__ == '__main__':
    app.run(debug=True)