# WHY: Inspect supplied weight arrays and head-only statistics to identify the mislabelling update.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","mislabel_matrix"]:
    a=np.asarray(W[name])
    print(name,a.shape,"min/max",a.min(),a.max(),"mean/std",a.mean(),a.std())
print("fc2 biases",W["fc2_b"])
print("fc1 biases",W["fc1_b"])
B=np.asarray(W["fc2_w"])
print("fc2 row means",B.mean(1))
print("fc2 row std",B.std(1))
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 row correlation\n",np.round(np.corrcoef(B),3))
print("fc1 leading singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[:30])
os.makedirs("/work",exist_ok=True)
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W.keys()})
