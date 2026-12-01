# WHY: Construct the stated weight-only conversion, with covariance-weighted rank-one merging of nearly collinear weight tensors and exact encoding of its affine remainder.
import numpy as np
from pathlib import Path
S=np.load('/work/source_arrays.npz')
M=np.load('/work/moments.npz')
T=np.load('/work/structural_sets.npz')
W0,b,A,c=S['src_W'],S['src_b'],S['src_A'],S['src_c']
lo,hi=S['box_lo'],S['box_hi']
mu,cov=M['mu'],M['cov']
B=np.c_[W0,b]
labels=np.load('/work/labels.npy')
excluded=set(np.r_[T['positive'],T['negative'],T['cancel']].tolist())
# E[[h;1][h;1]^T], built solely from feature mean and covariance.
H=np.empty((129,129))
H[:128,:128]=cov+np.outer(mu,mu)
H[:128,128]=mu; H[128,:128]=mu; H[128,128]=1.
rows=[]; cols=[]; diagnostics=[]
for group in np.unique(labels):
    ids=np.flatnonzero(labels==group)
    if any(int(i) in excluded for i in ids):
        assert all(int(i) in excluded for i in ids)
        continue
    if len(ids)==1:
        rows.append(B[ids[0]].copy())
        cols.append(.5*A[:,ids[0]].copy())
    else:
        reference=B[ids[0]]
        orient=np.sign(B[ids]@reference)
        tensor=.5*(A[:,ids]*orient)@B[ids]
        Q=tensor@H@tensor.T
        eigen,vec=np.linalg.eigh((Q+Q.T)/2)
        out=vec[:,-1]
        row=out@tensor
        if row@reference<0:
            out=-out;row=-row
        rows.append(row);cols.append(out)
        diagnostics.append((ids.tolist(),float(np.sqrt(np.maximum(eigen[:-1],0).sum()))))
Vnl=np.array(rows)[:,:128]
dnl=np.array(rows)[:,128]
Cnl=np.stack(cols,axis=1)
assert len(rows)==76
F=T['F']
L=F[:,:128]; k=c+F[:,128]
u,s,vh=np.linalg.svd(L,full_matrices=False)
Vlin=vh
Clin=u*s
lower=np.maximum(Vlin,0)@lo+np.minimum(Vlin,0)@hi
dlin=1.-lower
V=np.r_[Vnl,Vlin]
d=np.r_[dnl,dlin]
C=np.c_[Cnl,Clin]
e=k-Clin@dlin
assert V.shape==(88,128) and C.shape==(12,88)
for z in [V,d,C,e]:
    assert z.dtype==np.float64 and np.isfinite(z).all() and abs(z).max()<1e12
np.savez('/work/answer.npz',V=V,d=d,C=C,e=e)
np.savez('/work/conversion_parts.npz',Vnl=Vnl,dnl=dnl,Cnl=Cnl,L=L,k=k)
print("nonlinear / affine units",len(rows),len(s))
print("affine matrix reconstruction error",np.linalg.norm(Clin@Vlin-L))
print("box-positive margin",np.min(lower+dlin))
print("weight-tensor merging residuals",diagnostics)
print("maximum submitted magnitude",max(abs(z).max() for z in [V,d,C,e]))
# Prepare a fixed random validation subset. No activations or outputs are calculated.
idx=np.random.default_rng(8431).choice(512,400,replace=False)
np.save('/work/validation_indices.npy',idx)
for j in range(50):
    np.save(f'/work/cal_{j:02d}.npy',S['calibration'][idx[8*j:8*j+8]])
print("Saved answer and 50 batches of 8 calibration vectors.")
