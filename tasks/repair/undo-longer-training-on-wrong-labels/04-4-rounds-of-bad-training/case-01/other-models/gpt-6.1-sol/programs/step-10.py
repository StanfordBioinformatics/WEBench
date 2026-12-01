# WHY: Use a conservative row-location rule for output biases rather than transporting them through weight-distribution tails.
import numpy as np
from pathlib import Path
w=np.load('/work/source_weights.npz')
z=dict(np.load('/work/answer.npz'))
delta=z['V2'][:,:128]
bias_delta=1.5*delta.mean(1)
z['V2'][:,128]=bias_delta
for key in z:
    z[key]=np.asarray(z[key],dtype=np.float64)
    assert np.isfinite(z[key]).all()
    assert np.max(np.abs(z[key]))<=1e6
np.savez('/work/answer.npz',**z)
print('Final output biases:',w['fc2_b']+bias_delta)
print('Shapes:',{k:v.shape for k,v in z.items()})
print('Entry count:',sum(v.size for v in z.values()))
print('File bytes:',Path('/work/answer.npz').stat().st_size)
