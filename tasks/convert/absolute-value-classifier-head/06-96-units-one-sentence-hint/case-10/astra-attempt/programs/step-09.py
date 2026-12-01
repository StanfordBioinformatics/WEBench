# WHY: Correct the algebraic SVD sign convention for absolute-value units using source weight orientations only.
import numpy as np
z=np.load("/work/source_arrays.npz")
S,b,A,c,lo,hi=[z[k] for k in ["S","b","A","c","lo","hi"]]
labels=np.load("/work/group_info.npz")["labels"]
design=np.load("/work/design.npz")
positive=design["positive"]; cancel=set(design["cancel_groups"].tolist())
B=np.c_[S,b]
rows=[]; cols=[]
flipped=[]; residuals=[]
for k in range(labels.max()+1):
    g=np.where(labels==k)[0]
    if k in cancel or np.any(np.isin(g,positive)):
        continue
    if len(g)==1:
        r=B[g[0]].copy(); cc=A[:,g[0]]/2
    else:
        signs=np.sign(B[g]@B[g[0]])
        M=.5*A[:,g]@(B[g]*signs[:,None])
        u,s,vt=np.linalg.svd(M,full_matrices=False)
        r=vt[0].copy(); cc=u[:,0]*s[0]
        if r@B[g[0]]<0:
            r=-r; cc=-cc; flipped.append(g.tolist())
        residuals.append(np.linalg.norm(M-np.outer(cc,r)))
        assert np.all((B[g]*signs[:,None])@r>0)
        assert cc@(A[:,g].sum(axis=1))>0
    rows.append(r); cols.append(cc)
R=np.array(rows); D=np.array(cols).T
affine=.5*A@B+.5*A[:,positive]@B[positive]
affine[:,-1]+=c
L=affine[:,:128]; k=affine[:,-1]
shift=1-np.minimum(L,0)@hi-np.maximum(L,0)@lo
V=np.r_[R[:,:128],L]; d=np.r_[R[:,128],shift]
C=np.c_[D,np.eye(12)]; e=k-shift
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design.npz",R=R,D=D,affine=affine,positive=positive,cancel_groups=np.array(sorted(cancel)))
print("corrected group signs",flipped)
print("maximum group tensor residual",max(residuals))
print("number of nonlinear units",len(R))
