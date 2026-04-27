import pandas as pd
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import pickle
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType

# Load dataset
pdf = pd.read_csv('AI_Human.csv')

# Basic cleaning from the app: remove newlines, quotes, punctuation
stopwords = set()

# Using the same cleaning strategy as the existing app

def clean_text(text):
    if not isinstance(text, str):
        return ''
    for tag in ['\n', "'"]:
        text = text.replace(tag, '')
    text = ''.join([ch for ch in text if ch not in string.punctuation])
    return text

pdf['text'] = pdf['text'].astype(str).apply(clean_text)
X = pdf['text']
y = pdf['generated']

# Train a logistic regression model on the same feature pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(norm='l1')),
    ('clf', LogisticRegression(max_iter=1000, solver='liblinear')),
])

pipeline.fit(X, y)

# Save the trained model as a fallback pickle too
with open('logreg_pipeline.pkl', 'wb') as f:
    pickle.dump(pipeline, f)

# Convert to ONNX
initial_types = [('input', StringTensorType([None, 1]))]
model_onnx = convert_sklearn(pipeline, initial_types=initial_types, target_opset=16)
with open('ai_detector.onnx', 'wb') as f:
    f.write(model_onnx.SerializeToString())

print('Saved ai_detector.onnx')
