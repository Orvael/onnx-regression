# WIB 2026-12-01 10:47
import numpy as np
from sklearn.linear_model import LinearRegression
from onnx import helper, numpy_helper, checker, TensorProto
import onnxruntime as ort

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([60, 70, 80, 90, 100])
model = LinearRegression().fit(X, y)

# score = input * weight + bias, using basic ONNX ops that the browser runner supports
graph = helper.make_graph(
    [helper.make_node("MatMul", ["input", "weight"], ["product"]),
     helper.make_node("Add", ["product", "bias"], ["variable"])],
    "linear_regression",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 1])],
    [helper.make_tensor_value_info("variable", TensorProto.FLOAT, [None, 1])],
    [numpy_helper.from_array(model.coef_.reshape(1, 1).astype(np.float32), "weight"),
     numpy_helper.from_array(np.array([model.intercept_], dtype=np.float32), "bias")])
onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
onnx_model.ir_version = 8
checker.check_model(onnx_model)
with open("linear_regression.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

session = ort.InferenceSession("linear_regression.onnx", providers=["CPUExecutionProvider"])
pred = session.run(None, {"input": np.array([[3.5]], dtype=np.float32)})[0][0][0]
assert abs(pred - 85) < 1e-4, pred
print("ONNX prediction for 3.5 hours:", pred)
