# WHY: Inspect supplied weight arrays and head statistics to identify weight-only repair mechanisms.
import numpy as np, os
print("W type", type(W))
print("keys", list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","mislabel_matrix"]:
    a=np.asarray(W[name])
    print(name, a.shape, "min max mean sd", np.min(a),np.max(a),np.mean(a),np.std(a))
    if name in ["fc2_b","mislabel_matrix"]:
        print(a)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
print("fc2 row mean",B.mean(1))
print("fc2 row std",B.std(1))
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 row correlations\n",np.round(np.corrcoef(B),3))
print("fc1 mean row range",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 mean col range",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[:30])
os.makedirs("/work",exist_ok=True)
np.savez("/work/weights.npz", **{k: np.array(W[k]) for k in W.keys()})
