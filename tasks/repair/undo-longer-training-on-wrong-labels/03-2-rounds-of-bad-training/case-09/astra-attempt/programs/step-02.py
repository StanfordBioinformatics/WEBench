# WHY: Inspect supplied weights and head statistics for traces of the faulty fine-tune.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
np.savez("/work/head_original.npz", A=A, B=B, M=W["mislabel_matrix"])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for k in W:
    x=W[k]
    print(k,x.shape,"min/max",x.min(),x.max(),"mean/std",x.mean(),x.std())
print("fc2 row means",B[:,:128].mean(1))
print("fc2 row std",B[:,:128].std(1))
print("fc2 bias",B[:,-1])
print("fc1 row norm percentiles",np.percentile(np.linalg.norm(A[:,:128],axis=1),[0,10,25,50,75,90,100]))
print("fc1 bias percentiles",np.percentile(A[:,-1],[0,10,25,50,75,90,100]))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[:32])
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 row covariance\n",np.cov(B[:,:128]))
print("mislabel\n",W["mislabel_matrix"])
