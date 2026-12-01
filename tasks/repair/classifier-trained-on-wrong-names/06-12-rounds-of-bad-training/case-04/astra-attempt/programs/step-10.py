# WHY: Write the final low-rank weight-space repair and verify its algebraic reconstruction and schema.
import numpy as np
from pathlib import Path
z=np.load('/work/source_weights.npz')
cfg=np.load('/work/final_design.npz')
A=np.c_[z['fc1_w'],z['fc1_b']]
D=np.c_[z['fc2_w'],z['fc2_b']]
shift=cfg['shift']
bias_gain=float(cfg['bias_gain'])
Q=cfg['Q']; G=cfg['G']; H=np.eye(12)-G
C=D-(D@Q)@Q.T
C-=C.mean(0)
R=H@C
Ac=z['fc1_w']-z['fc1_w'].mean(1)[:,None]
n_out=np.linalg.norm(R[:,:128],axis=1)
n_path=np.linalg.norm(R[:,:128]@Ac,axis=1)
strength=np.sqrt(n_out*n_path)
scales=np.ones(12)
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]
for ids in groups:
    scales[ids]=np.sqrt(np.mean(strength[ids]**2))/strength[ids]
E=G@C+H@(scales[:,None]*R)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=shift
V1[:128,0]=1.
V1[128,0]=bias_gain
U2=np.eye(12,dtype=np.float64)
V2=np.ascontiguousarray((E-D).T,dtype=np.float64)
answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
np.savez('/work/answer.npz',**answer)

expected_A=A+np.outer(shift,np.r_[np.ones(128),bias_gain])
print('fc1 reconstruction error',np.max(np.abs(A+U1@V1.T-expected_A)))
print('fc2 reconstruction error',np.max(np.abs(D+U2@V2.T-E)))
print('edit ranks',np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print('group-mean preservation error',np.linalg.norm(G@(E-C)))
print('output nuisance residual',np.linalg.norm(E@Q))
print('within-group scales',scales)
print('submitted numbers',sum(v.size for v in answer.values()))
for k,v in answer.items():
    print(k,v.shape,v.dtype,'finite',bool(np.isfinite(v).all()))
print('file bytes',Path('/work/answer.npz').stat().st_size)
Path('/work/design.txt').write_text(
    'Weight-only repair. fc1: selective common-direction reactivation of learned '
    'units with negative target-minus-removed output contrast, bounded by the '
    'robust incoming mean; correlated bias correction. fc2: project away '
    'target/removed shared drift, uniform hidden direction, and the separated '
    'high-mean hidden-unit common direction; remove logit-common weights; '
    'balance within-group contrasts by geometric output/path weight norms '
    'while preserving the remaining group means. No network evaluations or '
    'photograph accuracy tests were performed.\n'
)
