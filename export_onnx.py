import pickle
from sklearn.pipeline import Pipeline
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType

clf = pickle.load(open('clf.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))

pipeline = Pipeline([('tfidf', tfidf), ('clf', clf)])

initial_types = [('input', StringTensorType([None, 1]))]
options = {clf: {'output_class_labels': True}}
model_onnx = convert_sklearn(pipeline, initial_types=initial_types, target_opset=16, options=options)

with open('ai_detector.onnx', 'wb') as f:
    f.write(model_onnx.SerializeToString())

print('Saved ai_detector.onnx')
