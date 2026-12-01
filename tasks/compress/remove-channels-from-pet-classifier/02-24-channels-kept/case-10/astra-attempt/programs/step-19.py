# WHY: Optimize coefficient tensors using the fixed downstream sensitivity metric.
import sys,numpy as np
sys.path.insert(0,'/work')
from padded_decompose import PaddedDecomposer,optimize
z=np.load('/work/padded_final.npz')['z']
obj=PaddedDecomposer(downstream_metric=True)
f,g=obj.evaluate(z)
rng=np.random.default_rng(104)
v=rng.standard_normal(z.size); v/=np.linalg.norm(v)
eps=1e-5
fd=(obj.evaluate(z+eps*v,gradient=False)-obj.evaluate(z-eps*v,gradient=False))/(2*eps)
print('downstream metric gradient',g@v,fd,'initial residual',f)
optimize(z,tag='downstream_final',degree=16,maxiter=1000,downstream_metric=True)
