# WHY: Construct the repair from measured weight distributions and fault-contrast geometry only, then encode it in the required low-rank factors.
import numpy as np
from scipy.special import expit
import json
w=np.load('/work/source_weights.npz')
A=w['fc1_w'].copy(); b=w['fc1_b'].copy()
B=w['fc2_w'].copy(); d=w['fc2_b'].copy()
S=np.array([1,2,5,6,7,10]); R=np.array([0,11]); K=np.array([3,4,8,9])
groups=[(0,[5,7,10]),(11,[1,2,6])]
q=np.linspace(.1,.9,17)
qhi=np.array([.85,.90,.95])
reference=np.quantile(B[K],q,axis=1).mean(1)
reference_hi=np.quantile(B[K],qhi,axis=1).mean(1)
C=B.copy()
parameters={}
for name,ids,sign in [('suppressed',S,1),('recipients',R,-1)]:
    pooled=np.quantile(B[ids],q,axis=1).mean(1)
    scale,offset=np.linalg.lstsq(np.c_[pooled,np.ones(len(q))],reference,rcond=None)[0]
    tail_offset=np.mean(reference_hi-scale*np.quantile(B[ids],qhi,axis=1).mean(1))
    offset=.5*(offset+tail_offset)
    delta=(scale-1)*B[ids]+offset
    if sign==1:
        delta=np.maximum(delta,0.0)
    else:
        delta=np.minimum(delta,0.0)
    C[ids]+=delta
    parameters[name]={'scale':float(scale),'offset':float(offset),
                      'mean_delta':float(delta.mean()),'min_delta':float(delta.min()),
                      'max_delta':float(delta.max())}
# Use two closely related weight-only drift templates, averaging to reduce model dependence.
m=A.mean(1)
X=np.c_[np.ones(128),A.std(1),np.linalg.norm(C,axis=0),
        C[[0,5,7,10]].mean(0),C[[1,2,6,11]].mean(0),C[K].mean(0)]
linear=np.stack([C[r]-C[ss].mean(0) for r,ss in groups],axis=1)
gated=np.stack([((C[r]-C[ss])*expit(C[ss]/.08)).mean(0)
                for r,ss in groups],axis=1)
drifts=[]
for name,D in [('linear',linear),('gated',gated)]:
    D=D-D.mean(0)
    Z=np.c_[X,D]
    coeff=np.linalg.lstsq(Z,m,rcond=None)[0][-2:]
    drifts.append(D@coeff)
    parameters[name+'_contrast_coefficients']=coeff.tolist()
drift=.5*(drifts[0]+drifts[1])
# Partially protect unaffected-vs-average readout directions, without claiming ReLU invariance.
protect=np.c_[np.ones(128),(C[K]-C.mean(0)).T]
Q=np.linalg.qr(protect,mode='reduced')[0]
drift=.85*(drift-.5*Q@(Q.T@drift))
drift-=drift.mean()
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-drift
V1[0,:128]=1.0
V1[0,128]=1.1
new_d=d.copy()
new_d[S]+=.04
new_d[R]-=.03
new_d[K]+=.10
U2=np.eye(12,dtype=np.float64)
V2=np.c_[C-B,new_d-d].astype(np.float64)
answer={'U1':U1,'V1':V1,'U2':U2,'V2':V2}
for key,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
np.savez('/work/answer.npz',**answer)
parameters.update({
    'first_layer_drift_std':float(drift.std()),
    'first_layer_edit_frobenius':float(np.linalg.norm(U1@V1)),
    'second_layer_edit_frobenius':float(np.linalg.norm(V2)),
    'first_layer_rank':int(np.linalg.matrix_rank(U1@V1)),
    'second_layer_rank':int(np.linalg.matrix_rank(V2)),
    'network_evaluations':0
})
with open('/work/repair_design.json','w') as f:
    json.dump(parameters,f,indent=2)
np.set_printoptions(precision=6,suppress=True)
print(json.dumps(parameters,indent=2))
print("Repaired output row means:",C.mean(1))
print("First-layer row-mean std before/after:",m.std(),(m-drift).std())
print("Unchanged unaffected output weight rows:",np.array_equal(C[K],B[K]))
print("Submission shapes:",{k:v.shape for k,v in answer.items()})
print("Submission maximum absolute entry:",max(float(np.abs(v).max()) for v in answer.values()))
