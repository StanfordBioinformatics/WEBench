# WHY: Compare previously recorded EXECUTE results; do not run either network
# or change the already-constructed weights.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    source = f["source__outputs"][0]
with np.load("/work/pass_2.npz") as f:
    target = f["answer__outputs"][0]

required = source[::4]
observed = target[:len(required)]
error = np.abs(observed-required)
print("Compared target steps:",len(required))
print("Maximum absolute error:",float(error.max()))
print("Maximum error by output:",error.max(axis=0))
print("Recorded source output values:",
      [np.unique(source[:,j]).tolist() for j in range(4)])
print("Recorded candidate output values:",
      [np.unique(target[:,j]).tolist() for j in range(4)])
assert np.array_equal(observed,required)
