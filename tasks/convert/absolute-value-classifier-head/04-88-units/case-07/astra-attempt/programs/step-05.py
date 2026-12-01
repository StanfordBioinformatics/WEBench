# WHY: Reduce only the affine weight matrix to rank 11 using covariance-weighted coefficient approximation, and encode it exactly with sign-fixed absolute units.
import numpy as np
S=np.load('/work/source_arrays.npz'); T=np.load('/work/stats.npz')
B=np.load('/work/construction.npz')
mu,cov=T['mu'],T['cov']; lo,hi=S['box_lo'],S['box_hi']
V0,d0,C0,L,k=[B[x] for x in ('V0','d0','C0','L','k')]
ev,U=np.linalg.eigh(L@cov@L.T)
U=U[:,::-1]; ev=ev[::-1]
P=U[:,:11]
F=P.T@L
Lr=P@F
kr=k+(L-Lr)@mu
shift=1-(np.maximum(F,0)@lo+np.minimum(F,0)@hi)
V=np.vstack([V0,F]); d=np.r_[d0,shift]; C=np.c_[C0,P]; e=kr-P@shift
assert V.shape==(88,128) and C.shape==(12,88)
np.savez('/work/answer.npz',V=V,d=d,C=C,e=e)
np.savez('/work/affine_analysis.npz',L=L,Lr=Lr,mu=mu,discarded=U[:,-1])
print('nonlinear units',len(V0),'affine units',F.shape[0])
print('affine singular values under covariance',np.sqrt(np.maximum(ev,0)))
print('affine truncation RMS from covariance',np.sqrt(max(ev[-1],0)/12))
print('affine truncation RMS / N',np.sqrt(max(ev[-1],0)/12)/2.696576195974192)
print('affine box lower bound',np.min(np.maximum(F,0)@lo+np.minimum(F,0)@hi+shift))
print('finite',all(np.isfinite(x).all() for x in (V,d,C,e)))
# Predetermine disjoint validation batches, without examining network behavior.
rng=np.random.default_rng(60217)
order=rng.permutation(len(S['calibration']))
np.save('/work/validation_order.npy',order)
for j in range(50):
    np.save('/work/validation_%02d.npy'%j,S['calibration'][order[8*j:8*j+8]])
