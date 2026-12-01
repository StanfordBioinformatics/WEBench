# WHY: Inspect the supplied arrays and compare output-unit weight directions.
import numpy as np
print("Arrays:", [(k, np.shape(v)) for k,v in W.items()])
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
K = np.asarray(W["known_units"]).astype(int)
def cosine(A):
    return A @ A.T / np.maximum(np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(A,axis=1)[None,:],1e-30)
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("known", K)
print("fc2 biases",b)
print("fc2 row norms",np.linalg.norm(F,axis=1))
print("fc2 cosine\n",cosine(F))
print("fc2 centered-row cosine\n",cosine(F-F.mean(axis=0)))
A=F @ W["fc1_w"]
print("fc2 x fc1 cosine\n",cosine(A))
np.savez("/work/weight_summary.npz", F=F, A=A, known=K)
