# WHY: Identify structural groups and affine additions using weights and mean/covariance only.
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.linalg import svdvals
G=np.load("/work/geometry.npz")
R=G["R"]; rn=G["rn"]; U=G["U"]; cos=G["cos"]
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
st=np.load("/work/stats.npz"); mu=st["mu"]; cov=st["cov"]
m=S@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
ng,lab=connected_components(np.abs(cos)>0.999, directed=False)
groups=[np.flatnonzero(lab==j) for j in range(ng)]
print("group count", ng, "sizes",np.unique([len(g) for g in groups],return_counts=True))
print("MULTI GROUPS: indices; input signs; scaled output cos; sum magnitude; mean/sd for first; row mismatch")
for g in groups:
    if len(g)<2: continue
    signs=np.sign(U[g]@U[g[0]])
    B=A[:,g]*rn[g]
    ac=B.T@B/np.outer(np.linalg.norm(B,axis=0),np.linalg.norm(B,axis=0))
    print(g.tolist(), signs.tolist(), "Acos",ac[0,1:].round(6).tolist(),
          "sum",round(np.linalg.norm(B.sum(axis=1)),6),
          "norms",np.linalg.norm(B,axis=0).round(6).tolist(),
          "m/sd",round(m[g[0]]/sd[g[0]],4),
          "diff",np.linalg.norm(U[g]*signs[:,None]-U[g[0]],axis=1).round(6).tolist())
print("SINGLETONS: index, b / input norm, m, sd, m/sd, A-norm times row-norm")
for g in groups:
    if len(g)>1: continue
    i=g[0]
    print(i, *(round(float(z),6) for z in [b[i]/np.linalg.norm(S[i]),m[i],sd[i],m[i]/sd[i],np.linalg.norm(A[:,i])*rn[i]]))
print("large standardized mean rows", np.where(np.abs(m/sd)>5)[0])
np.savez("/work/groups.npz",lab=lab,m=m,sd=sd)
