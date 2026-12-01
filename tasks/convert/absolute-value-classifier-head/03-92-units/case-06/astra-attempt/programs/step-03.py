# WHY: Build a weight-only grouping and examine affine ranks and sign-stability summaries.
import numpy as np
from scipy.linalg import eigh
z=np.load("/work/source_arrays.npz"); st=np.load("/work/summaries.npz")
W0,b,A=z["src_W"],z["src_b"],z["src_A"]
B=np.column_stack([W0,b]); r=np.linalg.norm(B,axis=1); U=B/r[:,None]
G=U@U.T
groups=[]; seen=set()
for i in range(128):
    if i in seen: continue
    g=[j for j in range(128) if abs(G[i,j])>.999]
    groups.append(g); seen.update(g)
cancel=[]; ordinary=[]
print("Groups:",len(groups))
for g in groups:
    if len(g)==1: ordinary.append(g); continue
    v=np.sum(A[:,g]*r[g],axis=1)
    strength=np.linalg.norm(v)
    gross=np.sum(np.linalg.norm(A[:,g],axis=0)*r[g])
    kind="cancel" if strength/gross<.02 else "merge"
    if kind=="cancel": cancel+=g
    else: ordinary.append(g)
    print(g,"signed cosine",G[g[0],g[-1]],"sum/gross",strength/gross,kind)
print("Remaining nonlinear groups:",len(ordinary))
m,s=st["premean"],st["presd"]
pos=[g[0] for g in ordinary if len(g)==1 and m[g[0]]/s[g[0]]>2]
neg=[g[0] for g in ordinary if len(g)==1 and m[g[0]]/s[g[0]]<-1.8]
print("Positive fold candidates:",pos)
print("Negative fold candidates:",neg)
print("Nonlinear units after those folds:",len(ordinary)-len(pos)-len(neg))
print("Cancellation IDs:",cancel)
L=A@W0/2
# Folding an abs term to signed affine adds the other half of its affine contribution.
Lfold=L.copy()
Lfold+=A[:,pos]@W0[pos]/2
Lfold-=A[:,neg]@W0[neg]/2
cov=st["cov"]
ev,Q=eigh(cov)
root=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
print("Affine singular values after folds, ordinary:",np.linalg.svd(Lfold,compute_uv=False))
print("Affine singular values after folds, covariance metric:",np.linalg.svd(Lfold@root,compute_uv=False))
for i in pos+neg:
    print("fold",i,"m/s",m[i]/s[i],"||A||*sd",np.linalg.norm(A[:,i])*s[i],
          "W positive L1 share",np.maximum(W0[i],0).sum()/np.abs(W0[i]).sum())
np.savez("/work/structure.npz",cancel=np.array(cancel),pos=np.array(pos),neg=np.array(neg))
