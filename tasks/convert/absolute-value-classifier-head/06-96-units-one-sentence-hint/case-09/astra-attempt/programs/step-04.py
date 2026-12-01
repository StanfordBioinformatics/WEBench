# WHY: Write target weights using ReLU-to-absolute algebra, weight-only pair factorization, and summary-statistic margin selection.
import numpy as np, json
from pathlib import Path
z=np.load("/work/source_arrays.npz")
ss=np.load("/work/summaries.npz")
S,b,A,c=z["src_W"],z["src_b"],z["src_A"],z["src_c"]
lo,hi=z["box_lo"],z["box_hi"]
mu,cov=ss["mu"],ss["cov"]
P=np.column_stack([S,b])
Q=P/np.linalg.norm(P,axis=1)[:,None]
G=Q@Q.T
pairs=[(i,j) for i in range(128) for j in range(i+1,128) if abs(G[i,j])>.99]
assert len({i for pair in pairs for i in pair})==2*len(pairs)
cancel=[]
merge=[]
for i,j in pairs:
    cosine=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    (cancel if cosine<-.99 else merge).append((i,j))
means=S@mu+b
stds=np.sqrt(np.einsum("ij,ij->i",S@cov,S))
linearize=np.argsort(-np.abs(means)/stds)[:10]
assert not set(linearize).intersection({i for pair in pairs for i in pair})
L=A@S/2
beta=c+A@b/2
for i in linearize:
    s=np.sign(means[i])
    L+=.5*s*np.outer(A[:,i],S[i])
    beta+=.5*s*A[:,i]*b[i]
rows=[]
cols=[]
merge_residuals=[]
for i,j in merge:
    sign=np.sign(G[i,j])
    T=.5*(np.outer(A[:,i],P[i])+np.outer(A[:,j],sign*P[j]))
    U,svals,VT=np.linalg.svd(T,full_matrices=False)
    out=U[:,0]
    ref=A[:,i]*np.linalg.norm(P[i])+A[:,j]*np.linalg.norm(P[j])
    if out@ref<0:
        out=-out
    row=out@T
    rows.append(row)
    cols.append(out)
    merge_residuals.append(float(np.linalg.norm(T-np.outer(out,row))))
used=set(linearize)
used.update(i for pair in pairs for i in pair)
for i in range(128):
    if i not in used:
        rows.append(P[i].copy())
        cols.append(.5*A[:,i])
assert len(rows)==84
V=np.zeros((96,128),dtype=np.float64)
d=np.zeros(96,dtype=np.float64)
C=np.zeros((12,96),dtype=np.float64)
V[:84]=np.asarray(rows)[:,:128]
d[:84]=np.asarray(rows)[:,128]
C[:,:84]=np.asarray(cols).T
# Each affine carrier is at least 1 throughout the complete feature box.
affine_min=np.maximum(L,0)@lo+np.minimum(L,0)@hi
shift=np.maximum(1.,1.-affine_min)
V[84:]=L
d[84:]=shift
C[:,84:]=np.eye(12)
e=beta-shift
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
report={"merged_pairs":merge,"cancelled_abs_pairs":cancel,
        "linearized_units":linearize.tolist(),
        "merge_tensor_residuals":merge_residuals,
        "affine_box_lower_bounds":(affine_min+shift).tolist()}
Path("/work/design.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
print("maximum submitted magnitude",max(np.max(np.abs(v)) for v in [V,d,C,e]))
# Preparing supplied inputs is not evaluating a network.
X=z["calibration"]
for k in range(50):
    np.save(f"/work/cal_{k:02d}.npy",X[8*k:8*k+8])
print("Saved answer and 50 disjoint batches of eight calibration vectors.")
