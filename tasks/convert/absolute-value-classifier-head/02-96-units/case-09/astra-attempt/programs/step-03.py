# WHY: Construct the target entirely from weight geometry, tensor decompositions, and exact box bounds.
import numpy as np
z=np.load("/work/source_arrays.npz")
S,b,A,c,lo,hi=[z[k] for k in ["S","b","A","c","lo","hi"]]
T=np.column_stack([S,b])
r=np.linalg.norm(T,axis=1); U=T/r[:,None]; G=U@U.T
pairs=[(j,i) for i in range(128) for j in range(i) if abs(G[i,j])>.9998]
assert len(set(i for p in pairs for i in p))==2*len(pairs)
cancel=[]; merge=[]
for i,j in pairs:
    ai=A[:,i]*r[i]; aj=A[:,j]*r[j]
    ratio=np.linalg.norm(ai+aj)/(np.linalg.norm(ai)+np.linalg.norm(aj))
    if G[i,j]>0 and ratio<.02:
        cancel.append((i,j))
    else:
        merge.append((i,j))
high=np.where(b>np.linalg.norm(S,axis=1))[0]
lower=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
risk=np.linalg.norm(A,axis=0)*np.maximum(-lower,0)/np.sqrt(12)
keep=high[np.argsort(-risk[high])[:2]]
linearize=np.array([i for i in high if i not in keep],dtype=int)
print("cancelling pairs",cancel)
print("merged pairs",merge)
print("high-bias units, rigorous linearization error bounds:")
for i in high:
    print(int(i),"b/||W||",b[i]/np.linalg.norm(S[i]),"lower",lower[i],"RMS bound",risk[i])
print("retained high-bias units",keep.tolist())
print("linearized high-bias units",linearize.tolist())

B=.5*(A@S)
g=c+.5*(A@b)
B+=.5*(A[:,linearize]@S[linearize])
g+=.5*(A[:,linearize]@b[linearize])
rows=[]; cols=[]
used=set(linearize.tolist()+[i for p in cancel for i in p])
residuals=[]
for i,j in merge:
    sign=1. if G[i,j]>0 else -1.
    P=.5*(np.outer(A[:,i],T[i])+np.outer(A[:,j],sign*T[j]))
    uu,ss,vv=np.linalg.svd(P,full_matrices=False)
    t=vv[0].copy(); a=uu[:,0]*ss[0]
    if t@T[i]<0:
        t=-t; a=-a
    rows.append(t); cols.append(a)
    residuals.append((i,j,float(np.linalg.norm(ss[1:]))))
    used.update([i,j])
for i in range(128):
    if i not in used:
        rows.append(T[i].copy()); cols.append(.5*A[:,i])
rows=np.array(rows); C0=np.column_stack(cols)
assert rows.shape==(84,129)
# Each last unit is strictly positive everywhere in the given box.
affine_lower=np.maximum(B,0)@lo+np.minimum(B,0)@hi
shift=1.-affine_lower
V=np.vstack([rows[:,:128],B])
d=np.concatenate([rows[:,128],shift])
C=np.column_stack([C0,np.eye(12)])
e=g-shift
assert V.shape==(96,128) and d.shape==(96,) and C.shape==(12,96) and e.shape==(12,)
for arr in [V,d,C,e]:
    assert arr.dtype==np.float64 and np.all(np.isfinite(arr)) and np.max(np.abs(arr))<=1e12
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design.npz",cancel=np.array(cancel),merge=np.array(merge),
         high=high,keep=keep,linearize=linearize,B=B,g=g)
print("merged tensor residual Frobenius norms:",residuals)
print("maximum parameter magnitudes:",[float(np.max(np.abs(x))) for x in [V,d,C,e]])
print("affine-unit box lower bounds:",
      (np.maximum(V[84:],0)@lo+np.minimum(V[84:],0)@hi+d[84:]).tolist())
# Save eight supplied vectors for an EXECUTE-only source/target comparison.
np.save("/work/probe_00.npy",np.asarray(W["calibration"])[np.arange(0,512,64)].copy())
