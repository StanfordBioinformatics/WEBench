# WHY: Write a rank-one neuron replacement from a stated analytic mechanism, using summaries and weights only.
import numpy as np, json
W0=np.load('/work/weights.npz')
S=np.load('/work/summaries.npz')
T=np.load('/work/eligible_summary.npz')
A=W0['fc1_w']; b=W0['fc1_b']; B=W0['fc2_w']
unit=lambda x: x/np.linalg.norm(x)

# Angular target/sibling contrast. Each sibling breed has equal weight.
t=unit(T['normalized_mean'])
c=unit(S['N'][9:12].mean(0))
contrast=unit(t-c)
common=unit(t+c)

# Fixed geometric cutoff: two-thirds of the distance from the angular
# bisector toward the target prototype.
half_angle_tangent=np.linalg.norm(t-c)/np.linalg.norm(t+c)
cutoff=(2.0/3.0)*half_angle_tangent

# Weight-only prior separates small dogs from the visually confusable
# long-haired-cat output. No regression or behavioral optimization.
prior=unit(A.T@(B[2]-B[1]))
direction=contrast + 0.5*prior - cutoff*common

# Fixed gain: twice a source/destination head Lipschitz scale, divided
# by the selected unit's fixed source/destination outgoing gap.
j=55
gap=float(B[3,j]-B[2,j])
gain=2*np.linalg.norm(B[2]-B[3])*np.linalg.norm(A,2)/gap

U=np.zeros((128,1),dtype=np.float64)
U[j,0]=1.0
V=np.zeros((1,129),dtype=np.float64)
V[0,:128]=gain*direction-A[j]
V[0,128]=-b[j]
np.savez('/work/answer.npz',U=U,V=V)
np.savez('/work/design_geometry.npz',direction=direction,contrast=contrast,
         common=common,prior=prior,gain=gain,cutoff=cutoff)
print('unit',j,'outgoing weights',B[:,j])
print('prototype cosine',float(t@c),'cutoff',cutoff,'gain',gain)
print('factor shapes',U.shape,V.shape,'max magnitude',np.max(np.abs(V)))
print('Summary-only directional means and standard deviations')
print('eligible target',float(T['normalized_mean']@direction),
      float(np.sqrt(direction@T['normalized_cov']@direction)))
for k in range(16):
    print(k,round(float(S['N'][k]@direction),4),
          round(float(np.sqrt(direction@S['Cn'][k]@direction)),4))
