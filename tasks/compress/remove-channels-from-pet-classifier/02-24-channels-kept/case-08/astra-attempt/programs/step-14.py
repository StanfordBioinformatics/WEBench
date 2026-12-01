# WHY: Write the final 24-channel weights and verify schema, finiteness, and the algebraic bias identity.
import numpy as np
import sys,hashlib
sys.path.insert(0,'/work')
from tensor_factor import coeff
T=np.load('/work/tensor_source.npz')
M=np.load('/work/spatial_metrics.npz')
name=open('/work/best16.txt').read().strip()
P=np.load(f'/work/factor16_{name}.npz')
R=P['V']@M['Xi']
_,_,mu=coeff(T['t'],16)
candidate_mean=P['means'].mean(axis=0)
ans={
    'conv6_w':(R@T['U']).reshape(24,128,7,1).astype(np.float64),
    'conv6_b':(R@T['b0']+P['t']).astype(np.float64),
    'fc1_w':P['C'].astype(np.float64),
    'fc1_b':(T['a']+T['B']@mu-P['C']@candidate_mean).astype(np.float64)
}
expected={'conv6_w':(24,128,7,1),'conv6_b':(24,),
          'fc1_w':(128,24),'fc1_b':(128,)}
for k,v in ans.items():
    assert v.shape==expected[k] and v.dtype==np.float64
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
np.savez('/work/answer.npz',**ans)
err=ans['fc1_b']+ans['fc1_w']@candidate_mean-(T['a']+T['B']@mu)
print('Final factor:',name)
print('Combined weight-tensor residual:',float(P['loss']))
print('Individual metric residuals:',P['pieces'].sum(axis=1))
print('Algebraic bias identity max error:',np.max(np.abs(err)))
print('Maximum submitted magnitude:',max(np.max(np.abs(v)) for v in ans.values()))
print('SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
