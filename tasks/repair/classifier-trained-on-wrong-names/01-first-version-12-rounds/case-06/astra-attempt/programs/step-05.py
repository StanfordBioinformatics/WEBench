# WHY: Compare fc1 input-space geometry with the unchanged conv6 filter geometry; no activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
K=np.asarray(W["conv6_w"]).reshape(128,-1)
Kn=K/np.linalg.norm(K,axis=1)[:,None]
u,s,vh=np.linalg.svd(A,full_matrices=False)
for name,M in [("conv6",K),("conv6 normalized",Kn),
               ("conv6 spatial mean",W["conv6_w"].mean((2,3))),
               ("conv6 augmented",np.column_stack([K,W["conv6_b"]]))]:
    q,t,_=np.linalg.svd(M,full_matrices=False)
    print(name, "leading singular values",t[:20])
    print("ones projection squared on first 1,3,6,12,24,48 components",
          [np.linalg.norm(q[:,:k].T@np.ones(128))**2/128 for k in [1,3,6,12,24,48]])
    print("fc1 top 12 right-vector squared projection on first 12 conv components",
          np.sum((vh[:12]@q[:,:12])**2,axis=1))
    print("fc1 top 8 vs conv top 8\n",vh[:8]@q[:,:8])
    print("fc1 energy cumulative in conv first k",
          [np.linalg.norm(A@q[:,:k])**2/np.linalg.norm(A)**2 for k in [1,3,6,12,24,48]])
print("fc1 positive-mean rows, normalized pairwise similarity")
idx=np.flatnonzero(A.mean(1)>.02)
Ac=A-A.mean(1,keepdims=True)
print("indices",idx)
print("mean Gram offdiag raw/rowcentered",
      (np.sum(A[idx]@A[idx].T)-np.sum(A[idx]**2))/(len(idx)*(len(idx)-1)),
      (np.sum(Ac[idx]@Ac[idx].T)-np.sum(Ac[idx]**2))/(len(idx)*(len(idx)-1)))
print("fc1 mean-vector cosine with all-ones", np.linalg.norm(A@np.ones(128))/np.linalg.norm(A)/np.sqrt(128))
