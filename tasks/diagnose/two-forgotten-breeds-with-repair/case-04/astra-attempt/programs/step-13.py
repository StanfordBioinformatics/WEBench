# WHY: Check diagnostic stability using weights only, then write the stated analytic head repair.
import numpy as np
z=np.load('/work/original.npz')
d=np.load('/work/repair_coefficients.npz')
F=z['fc2_w'].copy(); b=z['fc2_b'].copy()
Fc=F-F.mean(0)
U=d['U']; K=d['K']; M=d['M']; p=d['p']
beta=float(d['beta5'])
print("Pair stability under mean/offset assumptions:")
for mu in [.60,.65,.70,.75,.80,.85,.90]:
    pairs=[]
    for be in [-.20,-.10,0.,.10]:
        r=z['conv5_b']+mu*(U@p)-be
        score=Fc@K@r
        pairs.append(tuple(sorted(np.argsort(score)[:2].tolist())))
    print(mu,pairs)
print("Leave-one-channel-block-out diagnostic:")
T=Fc@K
for start in range(0,128,16):
    keep=np.ones(128);keep[start:start+16]=0
    score=T@(d['r']*keep)
    print(start,tuple(sorted(np.argsort(score)[:2].tolist())),np.round(score,2))
# Fixed repair: align composite kernel coefficients with the rank-one corrected
# conv5 hypothesis, with Tikhonov regularization on the head change.
ridge=0.03
v=np.linalg.solve(M@M.T+ridge*np.eye(128),M@d['e'])
delta_F=-np.outer(d['rho'],v)
F_new=F+delta_F
# Preserve the affine coefficient of the stated half-slope rectifier surrogate.
b_new=b-delta_F@d['q_bn']
mask=np.zeros(12,dtype=np.float64)
mask[[7,10]]=1.
np.savez('/work/answer.npz',
         mask=mask,
         fc2_w=np.asarray(F_new,dtype=np.float64),
         fc2_b=np.asarray(b_new,dtype=np.float64))
print("Saved /work/answer.npz")
print("mask",mask)
print("head edit Frobenius norm",np.linalg.norm(delta_F))
print("bias edit",b_new-b)
print("finite",np.isfinite(F_new).all() and np.isfinite(b_new).all())
print("schema",[(k,a.shape,str(a.dtype)) for k,a in np.load('/work/answer.npz').items()])
