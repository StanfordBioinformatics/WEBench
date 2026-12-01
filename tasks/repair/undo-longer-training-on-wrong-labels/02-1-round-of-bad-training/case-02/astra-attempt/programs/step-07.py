# WHY: Build the final rank-at-most-12 inverse-drift edit using only supplied weights.
# Block name: build_final_weight_repair
import numpy as np
from scipy.optimize import brentq, least_squares

D=np.load('/work/source_head.npz')
A=np.asarray(D['A'],dtype=np.float64)
B=np.asarray(D['B'],dtype=np.float64)
R=A[:,:128]; C=B[:,:128]
lost=np.array([0,1,3,7,8,10])
dest=np.array([2,4])
keep=np.array([5,6,9,11])
groups=[np.array([3,8,10]),np.array([0,1,7])]

# Output-offset calibration, mildly downweighting near-initialization units.
relevance=np.maximum(1-(1/(3*128))/R.var(1),0)
w=np.sqrt(relevance); w/=w.sum()
row_means=C@w
mu_l=row_means[lost].mean()
mu_d=row_means[dest].mean()
mu_k=row_means[keep].mean()
alpha=.10

# Monotone reversal for classes with no positive training labels.
wanted=mu_k-mu_l
def mean_increment(t):
    delta=np.maximum(t+alpha*(C[lost]-mu_l),0)
    return (delta@w).mean()
intercept=brentq(lambda t:mean_increment(t)-wanted,-.2,.2)
B0=B.copy()
B0[lost,:128]+=np.maximum(intercept+alpha*(C[lost]-mu_l),0)
for target,group in zip(dest,groups):
    signature=B0[group,:128].mean(0)
    signature-=signature@w
    B0[target,:128]-=(mu_d-mu_k)+alpha*signature
B0[lost,-1]+=2*wanted
B0[dest,-1]-=2*(mu_d-mu_k)

# Model the incoming drift using midpoint outgoing-weight contrasts.
Cmid=(C+B0[:,:128])/2
dmid=np.column_stack([
    Cmid[2]-Cmid[groups[0]].mean(0),
    Cmid[4]-Cmid[groups[1]].mean(0)
])
base=np.column_stack([
    np.ones(128),
    B0[[2,3,8,10],:128].mean(0),
    B0[[0,1,4,7],:128].mean(0),
    C[keep].T
])
controls=[
    base,
    np.column_stack([base,R.std(1),np.sqrt(np.mean(C*C,axis=0))])
]
coefs=[]
for control in controls:
    X=np.column_stack([control,dmid])
    initial=np.linalg.lstsq(X,R.mean(1),rcond=None)[0]
    fit=least_squares(lambda z:X@z-R.mean(1),initial,
                      loss='soft_l1',f_scale=.008)
    coefs.append(fit.x[-2:])
coef=np.mean(coefs,axis=0)
u=dmid@coef
delta_A=-np.outer(u,np.ones(129))

# A small first-order, nonuniform inverse of the known class-merging direction.
# This is a product of weights, not an evaluation on feature examples.
M=np.asarray(W['mislabel_matrix'],dtype=np.float64)
Cc=B0[:,:128]-B0[:,:128].mean(0,keepdims=True)
Rc=R-R.mean(1,keepdims=True)
reverse_direction=Cc.T@(np.eye(12)-M.T)@Cc@Rc
semantic_scale=.05
delta_A[:,:128]+=semantic_scale*reverse_direction

# Factor the incoming edit into the required width-12 representation.
left,s,right=np.linalg.svd(delta_A,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:]=left[:,:12]*np.sqrt(s[:12])
V1[:,:]=np.sqrt(s[:12])[:,None]*right[:12]
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(B0-B,dtype=np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,value in answer.items():
    assert value.dtype==np.float64
    assert np.isfinite(value).all()
    assert np.abs(value).max()<=1e6
assert np.array_equal(V2[keep],np.zeros((4,129)))
assert np.max(np.abs(U1@V1-delta_A))<1e-12
np.savez('/work/answer.npz',**answer)

print('Saved /work/answer.npz')
print('Robust midpoint drift coefficients:',coef)
print('Output suppressed uplift / recipient decrement:',wanted,mu_d-mu_k)
print('First-layer edit singular values:',s[:12])
print('First-layer edit norm:',np.linalg.norm(delta_A))
print('Second-layer edit norm:',np.linalg.norm(V2))
print('Factorization maximum error:',np.max(np.abs(U1@V1-delta_A)))
print('Unaffected output rows unchanged:',np.all(V2[keep]==0))
print('Maximum submitted entry:',max(np.abs(v).max() for v in answer.values()))
print('No network evaluations or photograph accuracy tests were performed.')
