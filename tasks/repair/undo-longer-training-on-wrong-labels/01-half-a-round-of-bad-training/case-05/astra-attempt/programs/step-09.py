# WHY: Construct the final low-rank repair from the measured weight-space drift and output calibration, then verify its algebra and schema.
import numpy as np
D=np.load('/work/source_weights.npz')
M=np.load('/work/drift_models.npz')
T=np.load('/work/centered_drift.npz')
K=np.load('/work/output_calibration.npz')

A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; c=D['fc2_b']
src=np.array([2,3,4,7,8,9]); rec=np.array([10,11])
dr=.65*M['tanh_drift']+.35*M['normalized_drift']

# Shared-coordinate reversal plus the conservatively scaled centered component.
delta1=np.column_stack([
    -dr[:,None]-.7*T['template'],
    -1.15*dr
])
left,s,right=np.linalg.svd(delta1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
# The designed edit has seven nonzero directions; the remaining budget is unused.
rank=7
U1[:,:rank]=left[:,:rank]*np.sqrt(s[:rank])
V1[:rank,:]=np.sqrt(s[:rank,None])*right[:rank,:]

_,missing_shift,recipient_shift,compensation=K['coef']
footprint=K['footprint']
Bnew=K['base'].copy()
Bnew[src]+=missing_shift
Bnew[rec]-=recipient_shift
Bnew+=compensation*footprint[:,None]

delta_bias=compensation*footprint
delta_bias=delta_bias.copy()
delta_bias[src]+=missing_shift
delta_bias[rec]-=recipient_shift
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([Bnew-B,delta_bias]).astype(np.float64)
arrays={'U1':U1,'V1':V1,'U2':U2,'V2':V2}
np.savez('/work/answer.npz',**arrays)

print("coefficients: missing, recipient, compensation",
      missing_shift,recipient_shift,compensation)
print("first edit reconstruction max error",np.max(np.abs(U1@V1-delta1)))
print("first edit singular values",s[:12])
for name,a in arrays.items():
    print(name,a.shape,a.dtype,"finite",np.isfinite(a).all(),"max magnitude",np.max(np.abs(a)))
print("number of submitted entries",sum(a.size for a in arrays.values()))
print("first/second edit Frobenius norms",np.linalg.norm(U1@V1),np.linalg.norm(U2@V2))
print("repaired first-layer mean/std",np.mean(A+(U1@V1)[:,:128]),np.std(A+(U1@V1)[:,:128]))
print("repaired output row mean/std:")
for j in range(12):
    print(j,round(Bnew[j].mean(),6),round(Bnew[j].std(),6))
assert set(arrays)=={'U1','V1','U2','V2'}
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6 for a in arrays.values())
assert np.max(np.abs(U1@V1-delta1))<1e-12
