# WHY: Fix a diagnostic-script typo and verify the multiscale weight-objective gradients.
p='/work/tensor_multiscale.py'
s=open(p).read().replace('mean=cmean,Kst=Kst,Ktt,','mean=cmean,Kst=Kst,Ktt=Ktt,')
open(p,'w').write(s)
import sys, numpy as np
sys.path.insert(0,'/work')
from tensor_multiscale import MultiScaleCompressor
M=MultiScaleCompressor()
x=np.load('/work/best_tensor12.npz')['x']
f,g=M.evaluate(x)
print('scale variances, probabilities',M.scales,M.probs,'weighted variance',M.scales@M.probs)
print('multiscale tensor loss at nominal optimum',f,'source tensor energy',M.constant)
rng=np.random.default_rng(27)
for kind in ['all','offsets']:
    d=rng.normal(size=x.shape)
    if kind=='offsets': d[:2048]=0
    d/=np.linalg.norm(d)
    eps=1e-5
    fd=(M.evaluate(x+eps*d,False)-M.evaluate(x-eps*d,False))/(2*eps)
    print('gradient',kind,'analytic',g@d,'finite difference',fd,'error',abs(g@d-fd))
