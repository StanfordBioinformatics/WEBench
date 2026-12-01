# WHY: Descriptive analysis of EXECUTE results and weight-only head comparisons.
import numpy as np
from scipy.special import softmax

p = np.stack([softmax(np.load(f"/work/pass_{k}.npz")["source__outputs"].astype(np.float64), axis=-1)
              for k in range(1,19)])
print("Translation/flip mean by breed:")
print(np.round(p.mean(axis=0).reshape(8,2,8).mean(axis=1),4))
print("Means by individual photograph:")
print(np.round(p.mean(axis=0),4))
print("Unreflected mean:")
print(np.round(p[:9].mean(axis=0).reshape(8,2,8).mean(axis=1),4))
print("Reflected mean:")
print(np.round(p[9:].mean(axis=0).reshape(8,2,8).mean(axis=1),4))

a = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
def cos(m):
    m = m / np.linalg.norm(m,axis=1,keepdims=True)
    return m @ m.T
print("Head row norms:", np.round(np.linalg.norm(a,axis=1),4))
print("Head biases:", np.round(b,4))
print("Head row cosines:")
print(np.round(cos(a),3))
print("Cosines of weight product fc2_w @ fc1_w (not an activation):")
print(np.round(cos(a @ np.asarray(W["fc1_w"],dtype=np.float64)),3))
