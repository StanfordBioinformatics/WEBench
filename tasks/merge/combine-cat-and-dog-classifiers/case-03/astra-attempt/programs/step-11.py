# WHY: Improve the weight-only compression objective by allowing deletion instead of forced dissimilar fusion.
from pathlib import Path
src=Path('/work/foldcone.py').read_text()
src=src.replace("n,cin,h,ww=w.shape\n    if C is None:C=np.eye(cin)",
"""n,cin,h,ww=w.shape
    if (h,ww)==(1,1):
        return geometry_original(w,b,C,R)
    if C is None:C=np.eye(cin)""",1)
start=src.index('def partition(F, importance, k, labels=None):')
end=src.index('def fold(w,b,imp,k,',start)
new=r'''
def partition(F, importance, k, labels=None):
    n=len(F)
    m=np.maximum(np.linalg.norm(F,axis=1),1e-10)
    Q=F/m[:,None]
    s=np.maximum(importance*m*m,1e-12)
    V=Q*s[:,None];mass=s.copy()
    members=[[i] for i in range(n)]
    if labels is not None:labels=list(labels)
    removed=[]
    while len(V)>k:
        gram=V@V.T
        lens=np.sqrt(np.maximum(np.diag(gram),0))
        newlen=np.sqrt(np.maximum(lens[:,None]**2+lens[None,:]**2+2*gram,0))
        cost=2*(lens[:,None]+lens[None,:]-newlen)
        np.fill_diagonal(cost,np.inf)
        if labels is not None:
            cost[np.array(labels)[:,None]!=np.array(labels)[None,:]]=np.inf
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        dc=2*lens-mass
        drop=int(np.argmin(dc))
        if dc[drop]<cost[i,j]:
            removed.extend(members[drop]);j=drop
        else:
            if i>j:i,j=j,i
            V[i]+=V[j];mass[i]+=mass[j];members[i]+=members[j]
        V=np.delete(V,j,0);mass=np.delete(mass,j)
        del members[j]
        if labels is not None:del labels[j]
    P=np.zeros((n,k));M=np.zeros((k,n));cs=[]
    for j,g in enumerate(members):
        norm=np.linalg.norm((Q[g]*s[g,None]).sum(0))
        M[j,g]=s[g]/m[g]/max(norm,1e-15)
        P[g,j]=m[g]
        q=(Q[g]*s[g,None]).sum(0)/max(norm,1e-15)
        cs.extend((Q[g]@q).tolist())
    print("zero-pruned",len(removed),"of",n)
    return M,P,members,np.array(cs)

'''
src=src[:start]+new+src[end:]
src=src.replace("P=sparse_weight_map(f,fn,P.argmax(1))",
"""keep=P.sum(1)>0
        P=sparse_weight_map(f,fn,P.argmax(1))
        P[~keep]=0""")
Path('/work/foldprune.py').write_text(src)
import numpy as np,sys
sys.path.insert(0,'/work')
import foldprune as F
S=np.load('/work/sources.npz')
E,I=F.build_early(S)
np.savez('/work/early_prune.npz',**E,**{'imp_'+k:v for k,v in I.items()})
F.build_rest(S,E,I,'/work/fold_prune.npz')
