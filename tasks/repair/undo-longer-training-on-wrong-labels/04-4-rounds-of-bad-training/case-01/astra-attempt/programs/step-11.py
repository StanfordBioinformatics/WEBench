# WHY: Write the stated weight-only repair in the required rank-12-factor schema and verify its algebraic properties.
import numpy as np
from pathlib import Path
d=np.load('/work/source_head.npz')
A,a,B,b=d['A'],d['a'],d['B'],d['b']
C=np.load('/work/weight_stats.npz')['C']
drift=np.load('/work/protected_drifts.npz')['row_protected']

# First-layer repair: reverse estimated shared-input and bias drift.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-drift[:,0]
U1[:,1]=-drift[:,1]
V1[0,:128]=1.0
V1[1,128]=1.0

# Output repair: reconstructed class-row locations/spreads.
# Bias updates use the row-average translation, mildly enlarged because
# output-bias gradients are not sparsified by hidden-unit dropout.
bias_change=1.2*(C.mean(axis=1)-B.mean(axis=1))
unaffected=np.array([3,4,8,9])
bias_change[unaffected]=0.0
U2=np.eye(12,dtype=np.float64)
V2=np.concatenate([C-B,bias_change[:,None]],axis=1).astype(np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for key,shape in [('U1',(128,12)),('V1',(12,129)),('U2',(12,12)),('V2',(12,129))]:
    z=answer[key]
    assert z.shape==shape and z.dtype==np.float64
    assert np.all(np.isfinite(z)) and np.max(np.abs(z))<=1e6
np.savez('/work/answer.npz',**answer)

D1=U1@V1; D2=U2@V2
assert np.array_equal(D2[unaffected],np.zeros((4,129)))
print('File:',Path('/work/answer.npz').stat().st_size,'bytes')
print('Entry counts:',{k:v.size for k,v in answer.items()})
print('Maximum factor magnitude:',max(np.max(np.abs(v)) for v in answer.values()))
print('Edit ranks:',np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print('Edit Frobenius norms:',np.linalg.norm(D1),np.linalg.norm(D2))
print('Unaffected output-row edit maximum:',np.max(np.abs(D2[unaffected])))
print('Unaffected output-row product with first-layer edit maximum:',
      np.max(np.abs(B[unaffected]@D1)))
print('Final output biases:',b+bias_change)
print('No network executions or accuracy tests were performed.')
