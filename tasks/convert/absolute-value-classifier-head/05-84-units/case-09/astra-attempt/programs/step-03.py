# WHY: Construct the 84-unit target by weight-only clustering, algebraic ReLU conversion,
# and box-positive encoding of the affine remainder. No network is evaluated.
import numpy as np
from scipy.sparse.csgraph import connected_components
z=np.load('/work/source_arrays.npz')
p=np.load('/work/analysis_arrays.npz')
W0,b,A,c=z['src_W'],z['src_b'],z['src_A'],z['src_c']
T,r,U,B=p['T'],p['r'],p['U'],p['B']
mu,cov=p['mu'],p['cov']
m=W0@mu+b
s=np.sqrt(np.einsum('ij,jk,ik->i',W0,cov,W0))
stable_pos=set(np.where(m/s>1.5)[0].tolist())
stable_neg=set(np.where(m/s< -1.5)[0].tolist())
n,lab=connected_components(np.abs(U@U.T)>.999,directed=False)
groups=[np.where(lab==k)[0] for k in range(n)]
# Start from the exact affine half of the ReLU identity.
F=.5*A@T
e0=c.copy()
rows=[]; cols=[]; cancelled=[]; nonlinear=[]
weight_residuals=[]
for ids in groups:
    if all(int(i) in stable_pos for i in ids):
        F += .5*A[:,ids]@T[ids]
        continue
    if all(int(i) in stable_neg for i in ids):
        F -= .5*A[:,ids]@T[ids]
        continue
    assert not any(int(i) in stable_pos|stable_neg for i in ids)
    aligned=U[ids].copy()
    signs=np.where(aligned@aligned[0]>=0,1.,-1.)
    aligned*=signs[:,None]
    coeff=B[:,ids]
    summed=coeff.sum(axis=1)
    ratio=np.linalg.norm(summed)/np.sum(np.linalg.norm(coeff,axis=0))
    if len(ids)>1 and ratio<.01:
        cancelled.append(ids.tolist())
        continue
    # Minimize the outer-product weight mismatch with the summed output column fixed.
    M=coeff@aligned
    row=(summed@M)/(summed@summed)
    rows.append(row); cols.append(.5*summed); nonlinear.append(ids.tolist())
    weight_residuals.append(np.linalg.norm(M-np.outer(summed,row)))
V0=np.array(rows); C0=np.array(cols).T
print("One-sided positive:",sorted(stable_pos))
print("One-sided negative:",sorted(stable_neg))
print("Cancelling pairs:",cancelled)
print("Nonlinear groups:",len(nonlinear),nonlinear)
print("Maximum group weight residual:",max(weight_residuals))
assert V0.shape==(72,129)
# Each affine output row uses one unit whose preactivation is strictly positive
# over the full supplied box, so |L_j h + shift_j| = L_j h + shift_j.
L=F[:,:128]
lower=np.maximum(L,0)@z['box_lo']+np.minimum(L,0)@z['box_hi']
shift=1.-lower
V=np.vstack([V0[:,:128],L])
d=np.r_[V0[:,128],shift]
C=np.c_[C0,np.eye(12)]
e=e0+F[:,128]-shift
np.savez('/work/answer.npz',V=V,d=d,C=C,e=e)
np.savez('/work/design_details.npz',linear_aug=F,
         nonlinear_groups=np.array([','.join(map(str,g)) for g in nonlinear]),
         stable_pos=np.array(sorted(stable_pos)),stable_neg=np.array(sorted(stable_neg)),
         cancelled=np.array(cancelled),weight_residuals=np.array(weight_residuals))
print("Shapes:",V.shape,d.shape,C.shape,e.shape)
print("Affine-map singular values:",np.linalg.svd(L,compute_uv=False))
print("Maximum submitted magnitude:",max(np.max(np.abs(x)) for x in [V,d,C,e]))
# Supplied examples are saved, not evaluated; these files are for EXECUTE only.
for k in range(32):
    np.save(f'/work/cal_{k:02d}.npy',z['calibration'][8*k:8*k+8])
