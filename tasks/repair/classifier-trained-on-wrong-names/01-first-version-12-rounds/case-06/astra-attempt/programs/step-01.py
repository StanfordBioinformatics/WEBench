# WHY: Inspect supplied weight statistics and head correlations to identify shared fine-tuning drift.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean", a.mean(), "std", a.std(), "norm", np.linalg.norm(a))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
print("mislabel_matrix\n",W["mislabel_matrix"])
print("fc2 biases",W["fc2_b"])
print("fc2 weight row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 row means",W["fc2_w"].mean(axis=1))
print("fc2 cosine\n",W["fc2_w"]@W["fc2_w"].T/np.outer(np.linalg.norm(W["fc2_w"],axis=1),np.linalg.norm(W["fc2_w"],axis=1)))
for n,a in [("fc1",A),("fc2",B)]:
    s=np.linalg.svd(a,compute_uv=False)
    print(n,"singular values",s)
np.savez("/work/original_head.npz",A=A,B=B)
