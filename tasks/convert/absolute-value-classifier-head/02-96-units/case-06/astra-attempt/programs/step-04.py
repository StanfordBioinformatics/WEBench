# WHY: Write the stated weight-only conversion and prepare untouched calibration inputs for EXECUTE.
import numpy as np
from pathlib import Path
w=np.asarray(W['src_W']); b=np.asarray(W['src_b']); a=np.asarray(W['src_A']); c=np.asarray(W['src_c'])
lo=W['box_lo']; hi=W['box_hi']
z=np.load('/work/weight_inspection.npz'); labels=np.load('/work/groups.npz')['labels']
mu=np.load('/work/summary.npz')['mu']
u=z['u']; norms=z['norm']; un=z['un']
groups=[np.where(labels==k)[0] for k in np.unique(labels)]
fixed=np.r_[np.where(np.abs(b)/norms>.7)[0],126]
signs=np.sign(w[fixed]@mu+b[fixed])
cancel=[]
vs=[]; ds=[]; cs=[]; retained=[]
for g in groups:
    if g[0] in fixed:
        assert len(g)==1
        continue
    aa=a[:,g]*norms[g]
    if len(g)>1 and np.linalg.norm(aa.sum(axis=1)) < .02*np.linalg.norm(aa,axis=0).sum():
        cancel.append(g.tolist())
        continue
    if len(g)==1:
        i=g[0]
        vs.append(w[i]); ds.append(b[i]); cs.append(a[:,i]/2)
    else:
        orient=np.sign(un[g]@un[g[0]])
        M=(a[:,g]/2)@(orient[:,None]*u[g])
        U,S,T=np.linalg.svd(M,full_matrices=False)
        vv=T[0].copy(); cc=U[:,0]*S[0]
        if vv@un[g[0]]<0:
            vv=-vv; cc=-cc
        vs.append(vv[:-1]); ds.append(vv[-1]); cs.append(cc)
    retained.append(g.tolist())
L=(a@w+(a[:,fixed]*signs)@w[fixed])/2
beta=c+(a@b+(a[:,fixed]*signs)@b[fixed])/2
affine_min=np.maximum(L,0)@lo+np.minimum(L,0)@hi
offset=1-affine_min
V=np.vstack([vs,L]).astype(np.float64)
d=np.r_[ds,offset].astype(np.float64)
C=np.column_stack([np.column_stack(cs),np.eye(12)]).astype(np.float64)
e=(beta-offset).astype(np.float64)
assert len(vs)==84
assert V.shape==(96,128) and C.shape==(12,96)
for x in [V,d,C,e]:
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e12
np.savez('/work/answer.npz',V=V,d=d,C=C,e=e)
np.savez('/work/design_details.npz',fixed=fixed,signs=signs,L=L,beta=beta)
print('Nonlinear units',len(vs),'affine units',12,'fixed',fixed.tolist(),'cancelled groups',cancel)
print('Affine-unit box minima', (affine_min+offset).tolist())
print('Largest submitted magnitude',max(np.max(np.abs(x)) for x in [V,d,C,e]))
# Only copy supplied inputs; do not compute any network activations or outputs here.
idx=np.random.default_rng(415).permutation(len(W['calibration']))[:400]
np.save('/work/evaluation_indices.npy',idx)
for k in range(50):
    np.save(f'/work/eval_{k:02d}.npy',W['calibration'][idx[8*k:8*k+8]])
print('Wrote /work/answer.npz and 50 batches of eight calibration inputs.')
