# WHY: Write a predetermined summary-direction gate, without regression, loss fitting, or behavior search.
import numpy as np
w=np.load('/work/weights.npz')
s=np.load('/work/summaries.npz')
base=np.load('/work/measured.npz')
G=s['feature_views']; breeds=s['breeds']
A=w['fc1_w']; b=w['fc1_b']; F=w['fc2_w']
src,dst=3,1
target_mask=(breeds==15)&(base['L'].argmax(1)==src)
mt=G[:,target_mask].mean((0,1))
means=s['means']
mc=means[12:15].mean(0)
mu=means[:12].mean(0)
reference=0.5*mc+0.5*mu

# An unlabeled, regularized coordinate scaling, fixed independently of candidate behavior.
C=s['global_cov']
tau=np.trace(C)/128
ev,Q=np.linalg.eigh(C)
metric=(Q*(1/np.sqrt(np.maximum(ev,0)+tau)))@Q.T
delta=mt-reference
direction=metric@delta
gap=direction@delta
direction=direction/gap
threshold=direction@reference+0.4

# A head-weight Lipschitz scale fixes the gain.
source_margin_scale=(np.linalg.norm(F[src]-F[dst])*
                     np.linalg.norm(A,2)*np.linalg.norm(mt))
j=100
assert F[dst,j]>np.max(F[[0,2,3],j])
gain=source_margin_scale/(F[dst,j]-F[src,j])
new_row=gain*np.r_[direction,-threshold]

U=np.zeros((128,2),dtype=np.float64)
V=np.zeros((2,129),dtype=np.float64)
U[j,0]=1
V[0]=new_row-np.r_[A[j],b[j]]
np.savez('/work/answer.npz',U=U,V=V)
np.savez('/work/design.npz',target_mean=mt,reference=reference,
         direction=direction,threshold=threshold,gain=gain,
         source_margin_scale=source_margin_scale,donor=j,tau=tau)
print('source-conditioned target indices',np.flatnonzero(target_mask))
print('regularization',tau,'summary gap',gap)
print('gain',gain,'source-margin slope',source_margin_scale,'threshold',threshold)
print('donor output weights',F[:,j])
print('rank upper bound',1,'max entry',max(abs(U).max(),abs(V).max()))
print('summary axis positions',
      np.round((means-reference)@direction,3))
