# WHY: Directly summarize EXECUTE outputs; inspect head-weight geometry without evaluating the network.
import numpy as np
from scipy.special import softmax
z = np.stack([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1,19)])
p = softmax(z.astype(np.float64), axis=-1)
np.set_printoptions(precision=3, suppress=True)
print("Mean probabilities per photograph, passes 1–18:\n",p.mean(axis=0))
print("Mean probabilities per breed:\n",p.reshape(18,8,2,8).mean(axis=(0,2)))
print("Top unit per breed:",p.reshape(18,8,2,8).mean(axis=(0,2)).argmax(axis=1))
a = np.asarray(W["fc2_w"])
print("fc2 row norms:",np.linalg.norm(a,axis=1))
print("fc2 biases:",np.asarray(W["fc2_b"]))
an = a/np.linalg.norm(a,axis=1,keepdims=True)
print("fc2 row cosines:\n",an@an.T)
b = a@np.asarray(W["fc1_w"])
bn = b/np.linalg.norm(b,axis=1,keepdims=True)
print("Weight-product row cosines (not network evaluations):\n",bn@bn.T)
