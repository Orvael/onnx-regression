# WIB 2026-12-01 10:15
import numpy as np
from sklearn.linear_model import LinearRegression
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as ort

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([60, 70, 80, 90, 100])
model = LinearRegression().fit(X, y)

onnx_model = convert_sklearn(model, initial_types=[("input", FloatTensorType([None, 1]))])
with open("linear_regression.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

session = ort.InferenceSession("linear_regression.onnx", providers=["CPUExecutionProvider"])
pred = session.run(None, {"input": np.array([[3.5]], dtype=np.float32)})[0][0][0]
assert abs(pred - 85) < 1e-4, pred
print("ONNX prediction for 3.5 hours:", pred)
