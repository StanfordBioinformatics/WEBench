# WHY: Compare weight-based compression bounds; no per-example activations or outputs are computed.
import numpy as np
from scipy.linalg import eigh, svdvals
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
R=np.column_stack([S,b])
st=np.load("/work/stats.npz"); mu=st["mu"]; cov=st["cov"]
H=np.zeros((129,129)); H[:128,:128]=cov+np.outer(mu,mu)
H[:128,128]=mu; H[128,:128]=mu; H[128,128]=1
v,Q=eigh(H); T=Q*np.sqrt(np.maximum(v,0))[None,:]
lab=np.load("/work/groups.npz")["lab"]
special=np.array([5,6,10,23,25,37,43,56,68,78,79,89])
cancel=np.array([9,95,13,28,17,41,51,67,81,113])
exclude=set(special)|set(cancel)
groups=[np.flatnonzero(lab==j) for j in np.unique(lab)]
groups=[g for g in groups if not set(g)&exclude]
rows=[]; coeff=[]; errs=[]
for g in groups:
    signs=np.sign(R[g]@R[g[0]])
    P=(A[:,g]*signs[None,:])@R[g]
    u,s,vh=np.linalg.svd(P@T,full_matrices=False)
    a=u[:,0]
    if a@(A[:,g]*np.linalg.norm(R[g],axis=1)[None,:]).sum(axis=1)<0:a=-a
    r=a@P
    rows.append(r); coeff.append(a/2)
    errs.append(np.linalg.norm(s[1:])/2/np.sqrt(12))
rows=np.array(rows); coeff=np.array(coeff).T
mm=rows[:,:128]@mu+rows[:,128]
ss=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",rows[:,:128],cov,rows[:,:128]),0))
# Norm bound for entirely omitting a singleton ReLU, using only its first two affine moments.
scores=[]
for gi,g in enumerate(groups):
    if len(g)!=1:continue
    i=g[0]
    m=S[i]@mu+b[i]; var=S[i]@cov@S[i]
    score=np.linalg.norm(A[:,i])*np.sqrt(var+max(m,0)**2)/np.sqrt(12)
    scores.append((score,int(i),m/np.sqrt(var)))
print("smallest singleton omission bounds:",sorted(scores)[:15])
print("groups",len(groups),"sum tensor rank1 residual RMS",sum(errs))
# A conservative Lipschitz bound for merging two abs directions with a common representative.
Z=rows@T
nr=np.linalg.norm(Z,axis=1); U=rows/nr[:,None]; B=coeff*nr[None,:]
cos=(Z/nr[:,None])@(Z/nr[:,None]).T
pairs=[]
for i in range(len(groups)):
    for j in range(i):
        sg=1 if cos[i,j]>=0 else -1
        # Retain the direction with larger coefficient; absorb the other.
        cost=min(np.linalg.norm(B[:,i]),np.linalg.norm(B[:,j]))*np.sqrt(max(2-2*abs(cos[i,j]),0))/np.sqrt(12)
        pairs.append((cost,groups[j].tolist(),groups[i].tolist(),abs(cos[i,j])))
print("best extra-merge Lipschitz RMS bounds:")
for z in sorted(pairs)[:15]:print(z)
dead=np.array([93,104,123])
keep=np.setdiff1d(np.arange(128),np.r_[special,dead])
L=0.5*A[:,keep]@S[keep]+A[:,special]@S[special]
v,Q=eigh(cov); Tcov=Q*np.sqrt(np.maximum(v,0))[None,:]
print("L after dropping three, sv:",svdvals(L@Tcov))
for rank in [9,10,11,12]:
    print("rank",rank,"discarded summary RMS",np.linalg.norm(svdvals(L@Tcov)[rank:])/np.sqrt(12))
np.savez("/work/core.npz",rows=rows,coeff=coeff,group_ids=np.array([g[0] for g in groups]),H=H,T=T)
