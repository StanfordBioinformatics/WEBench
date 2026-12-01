# WHY: Construct the 96-unit head algebraically from weights and box bounds.
# No source or candidate is evaluated here.
import numpy as np
D=np.load('/work/source_arrays.npz')
S,b,A,c,lo,hi=(D[k] for k in ['S','b','A','c','lo','hi'])
Z=np.column_stack([S,b]); nr=np.linalg.norm(Z,axis=1)
sim=(Z/nr[:,None])@(Z/nr[:,None]).T
pairs=[(j,i) for i in range(128) for j in range(i) if abs(sim[i,j])>.999]
assert len(pairs)==26 and len(set(sum(([i,j] for i,j in pairs),[])))==52
positive=np.array([17,18,19,22,33,48,57,69,97,106,112,117])
used=set(positive.tolist())
rows=[]; cols=[]; canceled=[]; merged=[]
for j,i in pairs:
    used.update([j,i])
    sign=1.0 if sim[i,j]>0 else -1.0
    outcos=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    if sign>0 and outcos < -.999:
        canceled.append((j,i))
        continue
    # If oriented input forms have the same sign, their combined
    # abs contribution is the following coefficient tensor times that sign.
    T=0.5*(np.outer(A[:,j],Z[j])+np.outer(A[:,i],sign*Z[i]))
    U,s,VT=np.linalg.svd(T,full_matrices=False)
    a=U[:,0]*np.sqrt(s[0]); z=VT[0]*np.sqrt(s[0])
    if z@Z[j]<0:
        a=-a; z=-z
    rows.append(z); cols.append(a)
    merged.append((j,i))
for i in range(128):
    if i not in used:
        rows.append(Z[i].copy()); cols.append(0.5*A[:,i])
rows=np.array(rows); cols=np.array(cols).T
assert rows.shape==(84,129)
# Keep the full original affine half, including all cancellation-pair perturbations.
B=0.5*(A@S)+0.5*(A[:,positive]@S[positive])
t=c+0.5*(A@b)+0.5*(A[:,positive]@b[positive])
# One guaranteed-positive absolute-value unit for each output row of B.
lower=np.maximum(B,0)@lo+np.minimum(B,0)@hi
shifts=1.0-lower
V=np.vstack([rows[:,:128],B])
d=np.concatenate([rows[:,128],shifts])
C=np.column_stack([cols,np.eye(12)])
e=t-shifts
np.savez('/work/answer.npz',V=V,d=d,C=C,e=e)
np.savez('/work/design.npz',positive=positive,canceled=np.array(canceled),
         merged=np.array(merged),B=B,t=t)
print('Nonlinear units',rows.shape[0],'affine-carrying units',12)
print('Canceled pairs',canceled)
print('Merged pairs',merged)
print('Affine singular values',np.linalg.svd(B,compute_uv=False))
print('Guaranteed affine-unit lower bounds',lower+shifts)
print('Maximum parameter magnitude',max(np.max(np.abs(x)) for x in [V,d,C,e]))
# Prepare raw calibration vectors for EXECUTE, without computing network quantities.
np.save('/work/probe_000_007.npy',D['cal'][:8])
