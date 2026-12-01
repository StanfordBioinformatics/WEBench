# WHY: Construct an analytic inverse-drift candidate from weights and the supplied label map,
# and measure edit magnitudes without running any network.
import numpy as np
from scipy.optimize import brentq
D=np.load('/work/source_head.npz'); A=D['A']; B=D['B']
R=A[:,:128]; C=B[:,:128]
lost=np.array([0,1,3,7,8,10]); dest=np.array([2,4]); keep=np.array([5,6,9,11])
groups=[np.array([3,8,10]),np.array([0,1,7])]
mu_l=C[lost].mean(); mu_d=C[dest].mean(); mu_k=C[keep].mean()
# Use unaffected output-weight means as an exchangeable-class reference.
# The small affine term models stronger monotone suppression of supportive weights.
alpha=.10
wanted=mu_k-mu_l
intercept=brentq(lambda t:np.maximum(t+alpha*(C[lost]-mu_l),0).mean()-wanted,-.2,.2)
B0=B.copy()
lost_delta=np.maximum(intercept+alpha*(C[lost]-mu_l),0)
B0[lost,:128]+=lost_delta
for target,group in zip(dest,groups):
    signature=B0[group,:128].mean(0)
    signature-=signature.mean()
    B0[target,:128]-=(mu_d-mu_k)+alpha*signature
# Bias gradients are unattenuated by hidden-unit dropout or inactivity.
B0[lost,-1]+=.04
B0[dest,-1]-=.02
# Infer the uniform-channel drift using a cross-layer weight regression.
m=R.mean(1)
q1=C[[2,3,8,10]].mean(0); q2=C[[0,1,4,7]].mean(0)
d=np.column_stack([C[2]-C[groups[0]].mean(0),C[4]-C[groups[1]].mean(0)])
control=np.column_stack([np.ones(128),q1,q2,C[keep].T,R.std(1),np.sqrt(np.mean(C*C,0))])
coef=np.linalg.lstsq(np.column_stack([control,d]),m,rcond=None)[0][-2:]
# Midpoint outgoing weights approximate the directions seen along the fine-tune trajectory.
Cmid=(C+B0[:,:128])/2
dmid=np.column_stack([Cmid[2]-Cmid[groups[0]].mean(0),Cmid[4]-Cmid[groups[1]].mean(0)])
u=dmid@coef
Delta_uniform=-u[:,None]*np.ones((1,129))
# First-order nonuniform reverse direction; all factors are weight-derived.
M=np.asarray(W['mislabel_matrix'])
Cc=B0[:,:128]-B0[:,:128].mean(0,keepdims=True)
Rc=R-R.mean(1,keepdims=True)
T=Cc.T@(np.eye(12)-M.T)@Cc
semantic=np.column_stack([T@Rc,np.zeros(128)])
print('output means: suppressed/recipient/unaffected',mu_l,mu_d,mu_k)
print('lost restoration intercept',intercept,'mean',lost_delta.mean(),'range',lost_delta.min(),lost_delta.max())
print('uniform drift coefficients',coef)
print('uniform correction norm/max',np.linalg.norm(Delta_uniform),np.max(np.abs(Delta_uniform)))
print('uniform shift mean/std',u.mean(),u.std())
for scale in [0,.05,.10,.15]:
    e=Delta_uniform+scale*semantic
    print('semantic scale',scale,'semantic norm',scale*np.linalg.norm(semantic),
          'total norm',np.linalg.norm(e),'max entry',np.abs(e).max(),
          'singular values',np.linalg.svd(e,compute_uv=False)[:9])
print('fc2 edit row norms',np.linalg.norm(B0-B,axis=1))
print('restored fc2 means',B0[:,:128].mean(1))
print('restored fc2 row std',B0[:,:128].std(1))
np.savez('/work/repair_design.npz',B0=B0,Delta_uniform=Delta_uniform,
         semantic=semantic,coef=coef,u=u,alpha=np.array(alpha))
