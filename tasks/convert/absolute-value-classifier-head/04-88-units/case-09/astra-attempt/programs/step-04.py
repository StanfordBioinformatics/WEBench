# WHY: Construct weights by ReLU-to-absolute algebra, weight-tensor merging, and box-certified affine encoding.
import numpy as np
z=np.load("/work/source_arrays.npz")
S,b,A,c,lo,hi=[z[k] for k in ("S","b","A","c","lo","hi")]
st=np.load("/work/stats.npz"); mu,cov=st["mean"],st["cov"]
s=np.load("/work/structure.npz")
pairs=s["pairs"].tolist(); pos=s["positive"].tolist(); dead=s["dead"][:6].tolist()
cancels={tuple(g) for g in s["cancel"].tolist()}
used=set(sum(pairs,[]))
groups=pairs+[[i] for i in range(128) if i not in used]
T=np.c_[S,b]; r=np.linalg.norm(T,axis=1); U=T/r[:,None]
rows=[]; outs=[]; labels=[]; residuals=[]
for g in groups:
    if any(i in pos or i in dead for i in g) or tuple(g) in cancels:
        continue
    if len(g)==1:
        rows.append(T[g[0]])
        outs.append(.5*A[:,g[0]])
    else:
        signs=np.sign(U[g]@U[g[0]])
        aligned=U[g]*signs[:,None]
        coeff=A[:,g]*r[g][None,:]
        total=coeff.sum(1)
        M=coeff@aligned
        u=(total@M)/(total@total)
        rows.append(u)
        outs.append(.5*total)
        residuals.append(np.linalg.norm(M-np.outer(total,u)))
    labels.append(g)
nonlin=[i for i in range(128) if i not in pos and i not in dead]
B=A[:,pos]@S[pos]+.5*A[:,nonlin]@S[nonlin]
base=c+A[:,pos]@b[pos]+.5*A[:,nonlin]@b[nonlin]
lb=np.maximum(B,0)@lo+np.minimum(B,0)@hi
shift=np.maximum(0,-lb)+1
V=np.vstack([np.array(rows)[:,:128],B])
d=np.r_[np.array(rows)[:,128],shift]
C=np.c_[np.array(outs).T,np.eye(12)]
e=base-shift
assert V.shape==(88,128) and C.shape==(12,88)
np.savez("/work/answer.npz",V=V.astype(np.float64),d=d.astype(np.float64),
         C=C.astype(np.float64),e=e.astype(np.float64))
np.savez("/work/design_metadata.npz",inactive=np.array(dead),affine_positive=np.array(pos),
         cancelled=s["cancel"],affine_lower=lb+shift)
print("nonlinear units",len(rows),"affine units",12)
print("omitted inactive units",dead)
print("merged weight residuals",residuals)
print("affine preactivation box lower bounds",lb+shift)
print("maximum parameter magnitude",max(np.max(np.abs(x)) for x in (V,d,C,e)))
# Store supplied vectors only, without multiplying them by network weights.
np.save("/work/calibration_inputs.npy",np.array(W["calibration"]))
np.save("/work/probe_00.npy",np.array(W["calibration"])[:8])
