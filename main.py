from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def prediction_confidence(clf, X):
    score = clf.decision_function(X)
    if score.ndim == 1:
        return sigmoid(score)[0]
    return sigmoid(score[:, 0])[0]

@app.route('/', methods=['GET', 'POST'])
def index():
    message = ""  # ✅ initialize here so GET requests don't crash
    if request.method == 'POST':
        message = request.form['message']
        clf_svm = pickle.load(open('clf.pkl','rb'))
        tfidf = pickle.load(open('tfidf.pkl','rb'))
        text = tfidf.transform([message])
        result = int(clf_svm.predict(text)[0])
        positive_confidence = prediction_confidence(clf_svm, text)
        confidence = positive_confidence if result == 1 else 1.0 - positive_confidence
        if result == 1:
            message = f'The text is likely written by AI (confidence: {confidence:.2%})'
        else:
            message = f'The text is likely written by Human (confidence: {confidence:.2%})'
    return render_template('main.html', params=message)

if __name__ == '__main__':
    app.run(debug=True)