# WHY: Analyze weight signs and incoming-feature geometry; no inputs or activations are computed.
import numpy as np
D = np.load("/work/weight_inspection.npz")
A, b, pairs, Ac = [D[k] for k in ("A","b","pairs","Ac")]
F = np.asarray(W["fc1_w"], float)
fb = np.asarray(W["fc1_b"], float)
print("fc2 positive fraction by row", np.round((A>0).mean(1),3))
print("fc2 row means", np.round(A.mean(1),4))
print("fc2 positive/negative norms")
print(np.round(np.stack([np.linalg.norm(np.maximum(A,0),axis=1),
                         np.linalg.norm(np.minimum(A,0),axis=1)],1),3))
print("fc1 row-sum quantiles", np.quantile(F.sum(1), [0,.1,.25,.5,.75,.9,1]))
print("fc1 column-sum quantiles", np.quantile(F.sum(0), [0,.1,.25,.5,.75,.9,1]))
print("fc1 positive fraction", (F>0).mean())
print("fc1 row-cosine offdiagonal quantiles")
C = F@F.T / np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
print(np.quantile(C[~np.eye(128,dtype=bool)], [0,.1,.25,.5,.75,.9,1]))
print("fc2 singular values", np.round(np.linalg.svd(Ac,compute_uv=False),3))
print("top three classes per centered fc2 column (first 32)")
for j in range(32):
    ix = np.argsort(Ac[:,j])[-3:][::-1]
    print(j, ix.tolist(), np.round(Ac[ix,j],3), "incoming row sum", round(F[j].sum(),3))
print("centered pair coordinate agreements:")
for s,t in pairs:
    u,v=Ac[s],Ac[t]
    print(int(s),int(t),
          "both pos", round(float(np.mean((u>0)&(v>0))),3),
          "opposite", round(float(np.mean((u*v)<0)),3),
          "sum norm",round(float(np.linalg.norm(u+v)),3),
          "max norm",round(float(np.linalg.norm(np.maximum(u,v))),3))
