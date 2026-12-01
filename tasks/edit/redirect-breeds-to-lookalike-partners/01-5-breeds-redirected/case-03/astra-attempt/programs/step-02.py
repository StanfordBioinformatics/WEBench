# WHY: Analyze weight geometry and feature sharing, without evaluating the network on any input.
import numpy as np
A=np.load("/work/weight_copy.npz")
V=A["fc2_w"]; b=A["fc2_b"]; F=A["fc1_w"]; c=A["fc1_b"]
Q=V-V.mean(axis=0)
P=A["redirect"].astype(int)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("Raw fc2 quantiles",np.quantile(V,[0,.05,.25,.5,.75,.95,1]))
print("Centered fc2 quantiles",np.quantile(Q,[0,.05,.25,.5,.75,.95,1]))
print("positive feature counts per row", (Q>0).sum(axis=1))
print("class counts with positive coefficient per feature histogram", np.bincount((Q>0).sum(0),minlength=21))
print("fc2 featurewise mean range", V.mean(0).min(),V.mean(0).max())
print("fc1 row sum quantiles",np.quantile(F.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column sum quantiles",np.quantile(F.sum(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 positive fractions", np.mean(F>0))
print("fc1 singular values",np.linalg.svd(F,compute_uv=False)[:40])
print("fc1 / fc2 Gram alignment")
G=F@F.T
D=Q.T@Q
ix=np.triu_indices(128,k=1)
print("off diagonal correlation",np.corrcoef(G[ix],D[ix])[0,1])
print("Gram traces",np.trace(G),np.trace(D),"inner-product",np.sum(G*D))
print("fc1 fc2 norm correlation",np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(Q,axis=0))[0,1])
print("fc1 row norms correlated with fc2 mean",np.corrcoef(np.linalg.norm(F,axis=1),V.mean(0))[0,1])
print("Pairs: norm, cosine, centered-sum norm, max norm, max sums")
for s,t in P:
    u=Q[s];v=Q[t]
    print(s,t,np.linalg.norm(u),np.linalg.norm(v),u@v/(np.linalg.norm(u)*np.linalg.norm(v)),
          np.linalg.norm(u+v),np.linalg.norm(np.maximum(u,v)), np.maximum(u,v).sum())
print("F coordinate max positive",np.max(F),"min negative",np.min(F))
print("F column norms",np.round(np.linalg.norm(F,axis=0),2))
print("fc2 feature coordinate norms",np.round(np.linalg.norm(Q,axis=0),2))
print("fc1 feature row sums",np.round(F.sum(1),2))
print("fc1 features most correlated")
Cn=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
ixsort=np.argsort(Cn[ix])
for idx in list(ixsort[-10:])+list(ixsort[:10]):
    i,j=ix[0][idx],ix[1][idx]
    print(int(i),int(j),round(Cn[i,j],3),round(np.corrcoef(Q[:,i],Q[:,j])[0,1],3))
