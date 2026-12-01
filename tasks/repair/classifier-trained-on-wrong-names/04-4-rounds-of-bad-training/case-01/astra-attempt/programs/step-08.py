# WHY: Construct the repair from the measured weight geometry and encode it in the required low-rank schema.
import numpy as np
import json

Z=np.load('/work/source_weights.npz')
J=np.load('/work/contrast_geometry.npz')
Q=J['Q'].astype(np.float64)
A=np.c_[Z['fc1_w'],Z['fc1_b']].astype(np.float64)
B=np.c_[Z['fc2_w'],Z['fc2_b']].astype(np.float64)
QT=Q[3:6]
q=QT.sum(axis=0)/np.sqrt(3.0)

# 1. Remove the shared output-weight nuisance direction, including its bias coordinate.
m=B.mean(axis=0)
Bp=B-np.outer(B@m,m)/(m@m)

# 2. Calibrate only the common retained-versus-merged weight mean.
#    Differences among the merged-away breeds are unchanged by this step.
target_mean=float(np.mean(q@Bp[:,:128]))
calibration=np.r_[np.full(128,target_mean),0.0]
Bc=Bp-np.outer(q,calibration)

# 3. Reverse the first-layer common shift along the inferred target direction.
d=q@Bp[:,:128]
d=d/np.linalg.norm(d)
common_weight_shift=float(np.mean(d@A[:,:128]))
common_bias_shift=float(d@A[:,-1])
r=np.r_[np.full(128,common_weight_shift),common_bias_shift]
A0=A-np.outer(d,r)

# 4. Isolate the three target-specific hidden directions from the eight
#    remaining group/breed contrasts.
C=Q@Bc[:,:128]
G=np.vstack([(C[0]-C[1])/np.sqrt(2.0),
             (C[0]+C[1]-2*C[2])/np.sqrt(6.0)])
S=np.vstack([G,C[6:]])
_,_,VS=np.linalg.svd(S,full_matrices=False)
D=C[3:6]-(C[3:6]@VS.T)@VS
_,_,VD=np.linalg.svd(D,full_matrices=False)
H=VD.T

# 5. Match pooled conditional first-layer weight energies.
#    All operands here are weight matrices or weight-derived directions.
K=np.vstack([G,C[3:]])
A_center=A0[:,:128]-A0[:,:128].mean(axis=1,keepdims=True)
energies=[]
for i in range(K.shape[0]):
    other=np.delete(K,i,axis=0)
    _,_,VO=np.linalg.svd(other,full_matrices=False)
    ri=K[i]-(K[i]@VO.T)@VO
    ri=ri/np.linalg.norm(ri)
    energies.append(float(np.sum((ri@A_center)**2)))
energies=np.array(energies)
gamma=float(np.sqrt(energies[5:].mean()/energies[2:5].mean()))

# Pooled output-layer within-group contrast energy balance.
beta=float(np.sqrt(np.mean(np.sum(C[6:]**2,axis=1))/
                   np.mean(np.sum(C[3:6]**2,axis=1))))
Anew=A0+(gamma-1.0)*H@(H.T@A0)
Bnew=Bc+(beta-1.0)*QT.T@(QT@Bc)

# Explicit rank <=4 factorization for layer 1; rank <=12 for layer 2.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=d
V1[:,0]=-r
U1[:,1:4]=H
V1[:,1:4]=((gamma-1.0)*(H.T@A0)).T
U2=np.eye(12,dtype=np.float64)
V2=(Bnew-B).T.copy().astype(np.float64)

assert np.allclose(A+U1@V1.T,Anew,rtol=1e-12,atol=1e-12)
assert np.allclose(B+U2@V2.T,Bnew,rtol=1e-12,atol=1e-12)
for tensor in [U1,V1,U2,V2]:
    assert tensor.dtype==np.float64 and np.isfinite(tensor).all()
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)

metrics={
    'output_target_mean_removed':target_mean,
    'fc1_common_weight_shift':common_weight_shift,
    'fc1_common_bias_shift':common_bias_shift,
    'fc1_conditional_gain':gamma,
    'fc2_target_contrast_gain':beta,
    'fc1_edit_norm':float(np.linalg.norm(Anew-A)),
    'fc2_edit_norm':float(np.linalg.norm(Bnew-B)),
    'fc1_edit_rank':int(np.linalg.matrix_rank(U1@V1.T)),
    'fc2_edit_rank':int(np.linalg.matrix_rank(U2@V2.T)),
    'submitted_numbers':int(U1.size+V1.size+U2.size+V2.size),
    'network_executions':0
}
with open('/work/repair_design.json','w') as f:
    json.dump(metrics,f,indent=2)
print(json.dumps(metrics,indent=2))
print('Layer-1 edit singular values:',np.linalg.svd(U1@V1.T,compute_uv=False)[:8])
print('Saved /work/answer.npz')
