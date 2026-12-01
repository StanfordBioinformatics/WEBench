# WHY: Define and inspect a covariance-weighted, weight-tensor-only ridge-merging construction; no network evaluation or behavioral fitting.
import numpy as np
from pathlib import Path
z=np.load("/work/source_arrays.npz"); S=z["S"]; b=z["b"]; A=z["A"]
m=np.load("/work/moments.npz"); mu=m["mu"]; cov=m["cov"]
G=np.load("/work/augmented_moment.npy")
T=np.column_stack([S,b])
pairs=np.load("/work/pairs.npy")
pos=[5,6,10,23,25,37,43,56,68,78,79,89]
neg=[93,104,123]
cancel=[]; groups=[]
used=set(pos+neg)
for i,j in pairs:
    if np.dot(A[:,i],A[:,j])<0 and np.dot(T[i],T[j])>0:
        cancel.extend([int(i),int(j)]); used|={int(i),int(j)}
    else:
        groups.append([int(i),int(j)]); used|={int(i),int(j)}
groups += [[i] for i in range(128) if i not in used]
eig,Q=np.linalg.eigh(G)
R=Q*np.sqrt(np.maximum(eig,0))[None,:]
def compress(ids):
    ref=T[ids[0]]
    signs=np.array([1 if ref@G@T[i]>=0 else -1 for i in ids])
    M=(A[:,ids]*signs)@T[ids]*.5
    U,s,_=np.linalg.svd(M@R,full_matrices=False)
    cc=U[:,0]
    orient=np.sum(A[:,ids]*np.sqrt(np.einsum("ij,jk,ik->i",T[ids],G,T[ids]))[None,:],axis=1)
    if cc@orient<0: cc=-cc
    vv=cc@M
    scale=np.sqrt(vv@G@vv)
    return vv/scale,cc*scale
base=[(ids,*compress(ids)) for ids in groups]
def score(x,y,alpha):
    _,v,a=x; _,w,bb=y
    corr=abs(float(v@G@w)); corr=min(corr,1.)
    aa=float(a@a); b2=float(bb@bb); ab=float(a@bb)
    if ab<0 or corr<.65: return np.inf
    tr=aa+b2+2*ab*corr
    det=max((aa*b2-ab*ab)*(1-corr*corr),0)
    s2=.5*(tr-np.sqrt(max(tr*tr-4*det,0)))
    angular=(np.sqrt(aa*b2)/(np.sqrt(aa)+np.sqrt(b2)))**2*(1-corr)**1.5
    return max(s2,0)+alpha*angular
print("base nonlinear groups",len(base),"positive",len(pos),"negative",len(neg),"cancel",cancel)
for alpha in [.25,1,4]:
    items=base.copy(); merges=[]
    for _ in range(7):
        choices=[(score(items[i],items[j],alpha),i,j) for i in range(len(items)) for j in range(i)]
        val,i,j=min(choices)
        g1=items[i][0]; g2=items[j][0]
        merges.append((g1,g2,np.sqrt(val/12),abs(items[i][1]@G@items[j][1])))
        ids=g1+g2
        new=(ids,*compress(ids))
        items=[x for k,x in enumerate(items) if k not in (i,j)]+[new]
    print("alpha",alpha)
    for a,b,s,co in merges:
        print(a,b,"weight score",round(s,6),"incoming cosine",round(co,6))
# Save the exact code mechanism for subsequent construction.
code = '''
import numpy as np
def ridge_compress(ids,T,A,G,R):
    ref=T[ids[0]]
    signs=np.array([1. if ref@G@T[i]>=0 else -1. for i in ids])
    M=.5*(A[:,ids]*signs)@T[ids]
    U,s,_=np.linalg.svd(M@R,full_matrices=False)
    cc=U[:,0]
    orient=np.sum(A[:,ids]*np.sqrt(np.einsum("ij,jk,ik->i",T[ids],G,T[ids]))[None,:],axis=1)
    if cc@orient<0: cc=-cc
    vv=cc@M
    scale=np.sqrt(vv@G@vv)
    return vv/scale,cc*scale
def merge_score(x,y,alpha,G):
    _,v,a=x; _,w,b=y
    corr=min(abs(float(v@G@w)),1.)
    aa=float(a@a); bb=float(b@b); ab=float(a@b)
    if ab<0 or corr<.65: return np.inf
    tr=aa+bb+2*ab*corr
    det=max((aa*bb-ab*ab)*(1-corr*corr),0.)
    s2=.5*(tr-np.sqrt(max(tr*tr-4*det,0.)))
    angular=(np.sqrt(aa*bb)/(np.sqrt(aa)+np.sqrt(bb)))**2*(1-corr)**1.5
    return max(s2,0.)+alpha*angular
'''
Path("/work/design.py").write_text(code)
