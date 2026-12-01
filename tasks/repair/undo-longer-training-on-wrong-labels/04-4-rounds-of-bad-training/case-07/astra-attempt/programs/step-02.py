# WHY: Measure head weight correlations and cross-layer alignment to distinguish common drift from class-specific structure.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("fc1 row mean percentiles", np.percentile(A.mean(1),[0,10,25,50,75,90,100]))
print("fc1 row norm percentiles", np.percentile(np.linalg.norm(A,axis=1),[0,10,25,50,75,90,100]))
print("fc1 column mean percentiles", np.percentile(A.mean(0),[0,10,25,50,75,90,100]))
print("fc2 row percentiles")
for i in range(12): print(i, np.percentile(B[i],[0,10,25,50,75,90,100]))
print("fc2 row correlations\n",np.corrcoef(B))
print("Correlation B vs fc1 row statistics:")
stats=np.array([A.mean(1),np.linalg.norm(A,axis=1),b, np.maximum(A,0).sum(1), np.minimum(A,0).sum(1)])
print(np.corrcoef(np.concatenate([B,stats]))[:12,12:])
print("fc1 x fc2 singular directions:")
u,s,v=np.linalg.svd(A,full_matrices=False)
print("B @ U first 12\n", B@u[:,:12])
print("fc1 and fc2 per-neuron table, ordered by fc1 row means: id, mean A, norm A, b, B[:,id]")
for i in np.argsort(A.mean(1)):
    print(i, np.round([A[i].mean(),np.linalg.norm(A[i]),b[i]],3),np.round(B[:,i],3))
for k in ["conv6_w","conv6_b","attn_q"]:
    t=np.asarray(W[k])
    print(k,t.shape,np.percentile(t,[0,10,25,50,75,90,100]))
