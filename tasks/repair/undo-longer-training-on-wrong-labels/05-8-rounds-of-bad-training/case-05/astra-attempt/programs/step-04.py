# WHY: Analyze weight-space signatures of a shared Adam drift and its class alignment.
import numpy as np
D=np.load("/work/head_source.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
q=np.ones(128)/np.sqrt(128)
U,s,V=np.linalg.svd(A,full_matrices=False)
print("First 16 singular values",s[:16])
print("Right singular overlap with coordinate-mean direction",V[:16]@q)
print("Left singular overlap with output rows:\n",(C@U[:,:12])/np.linalg.norm(C,axis=1)[:,None])
X=np.c_[np.ones(128),C.T]
for name,y in [("A row mean",A.mean(1)),("A bias",b)]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name, "regression coefficients [intercept, 12 classes]",coef)
    print("Explained fraction",1-np.var(y-X@coef)/np.var(y))
print("A column means",A.mean(0))
print("C receiver sum correlation with A mean",np.corrcoef(C[10]+C[11],A.mean(1))[0,1])
# Decompose A in the output row space, and examine the input-side directions.
B=np.linalg.lstsq(C.T,A,rcond=None)[0]
print("Coefficients B row norms",np.linalg.norm(B,axis=1))
print("B row means",B.mean(1))
print("B row cosines:\n", B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
v6=np.asarray(W["conv6_w"]).reshape(128,-1)
summaries=np.stack([np.ones(128),np.asarray(W["conv6_b"]),np.asarray(W["attn_q"]),
                    np.linalg.norm(v6,axis=1),v6.mean(1)])
print("B projections on trunk weight summaries, normalized:\n",
      B@summaries.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(summaries,axis=1)))
print("Extreme output column details: neuron, A mean, A bias, C[:,neuron]")
for k in np.argsort(C.sum(0))[:15]:
    print(k,A[k].mean(),b[k],C[:,k])
np.savez("/work/head_alignment.npz",B=B)
