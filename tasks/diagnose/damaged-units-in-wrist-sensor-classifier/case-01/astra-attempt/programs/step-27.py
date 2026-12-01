# WHY: Apply the conservative weight-space magnitude calibration and verify exact preservation of unflagged parameters.
import numpy as np,json
from scipy.fft import dct,idct
z=np.load('/work/source.npz');good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
diag=np.load('/work/assembled_diagnostics.npz')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
P=diag['temporal_predictions'].copy()
target=np.sqrt(np.mean(np.sum(C[good,:,1:4]**2,axis=2),axis=0))
actual=np.sqrt(np.sum(P[bad,:,1:4]**2,axis=2))
scale=(target[None,:]/np.maximum(actual,.05))**.25
for k,j in enumerate(bad):
    P[j,:,1:4]*=scale[k,:,None]
A=z['W1'].copy();b=z['b1'].copy()
A[bad]=idct(P[bad],axis=-1,norm='ortho').reshape(3,96)
b[bad]=diag['repair'][:,2]
mask=np.zeros(12,dtype=np.float64);mask[bad]=1.
np.savez('/work/answer.npz',corrupt_mask=mask,W1=A,b1=b)
with open('/work/repair_design.json') as f:design=json.load(f)
design['final_magnitude_calibration']={'DCT_modes':[1,2,3],'separate_channels':True,'power':.25,'scales':scale.tolist()}
design['network_execution_passes_used']=0
with open('/work/repair_design.json','w') as f:json.dump(design,f,indent=2)
ans=np.load('/work/answer.npz')
assert set(ans.files)=={'corrupt_mask','W1','b1'}
assert all(ans[k].dtype==np.float64 for k in ans.files)
assert np.array_equal(ans['W1'][good],z['W1'][good])
assert np.array_equal(ans['b1'][good],z['b1'][good])
assert np.array_equal(np.flatnonzero(ans['corrupt_mask']),bad)
assert all(np.isfinite(ans[k]).all() for k in ans.files)
print('Flagged zero-based units:',bad.tolist())
print('Calibration scales:',scale)
print('Repaired row norms:',np.linalg.norm(A[bad],axis=1))
print('Exact unflagged preservation and finite float64 schema verified.')
print('No network executions or accuracy tests were performed.')
