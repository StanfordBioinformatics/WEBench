# WHY: Inspect weight statistics to identify row-constant changes; no network is run.
import numpy as np
print("Arrays:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","mislabel_matrix"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(),a.std()))
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("fc1 row mean percentiles",np.percentile(A.mean(1),[0,5,10,25,50,75,90,95,100]))
print("fc1 row std percentiles",np.percentile(A.std(1),[0,5,10,25,50,75,90,95,100]))
print("fc1 bias percentiles",np.percentile(W["fc1_b"],[0,5,10,25,50,75,90,95,100]))
print("fc2 rows: mean, std, norm, bias")
print(np.column_stack([B.mean(1),B.std(1),np.linalg.norm(B,axis=1),W["fc2_b"]]))
print("mislabels",W["mislabel_matrix"])
print("fc1 leading singular values",np.linalg.svd(A,compute_uv=False)[:24])
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc1 means/bias correlation", np.corrcoef(A.mean(1),W["fc1_b"])[0,1])
print("fc2 means/bias correlation", np.corrcoef(B.mean(1),W["fc2_b"])[0,1])
