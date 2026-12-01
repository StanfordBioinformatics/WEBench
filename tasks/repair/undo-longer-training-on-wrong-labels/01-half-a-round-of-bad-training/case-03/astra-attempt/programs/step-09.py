# WHY: Write the selected weight-only repair in the required rank-12 factor format.
import numpy as np
Z=np.load('/work/saturated_model.npz')
u=np.asarray(Z['u'],dtype=np.float64)
delta=np.asarray(Z['delta'],dtype=np.float64)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-u
V1[0,:]=1.0

U2=np.eye(12,dtype=np.float64)
V2=np.repeat(delta[:,None],129,axis=1).astype(np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,arr in answer.items():
    assert arr.dtype==np.float64 and np.isfinite(arr).all()
    assert np.max(np.abs(arr))<=1e6
np.savez('/work/answer.npz',**answer)

print('Saved /work/answer.npz')
for name,arr in answer.items():
    print(name,arr.shape,arr.dtype,'max abs',np.max(np.abs(arr)))
print('Effective edit ranks',
      np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print('Edit Frobenius norms',
      np.linalg.norm(U1@V1),np.linalg.norm(U2@V2))
print('No network executions or photographic accuracy tests were performed.')
