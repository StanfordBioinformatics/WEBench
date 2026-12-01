# WHY: Compare local minima of the fixed weight-tensor objective, without any behavioral tests.
import numpy as np,sys
sys.path.insert(0,'/work')
from padded_decompose import optimize
for filename,tag in [('robust_seed5','downstream_alt5'),('tensor_seed41','downstream_alt41')]:
    D=np.load('/work/'+filename+'.npz')
    U=np.zeros((24,128)); U[:,:D['U'].shape[1]]=D['U']
    z=np.r_[U.ravel(),D['t']]
    optimize(z,tag=tag,degree=16,maxiter=1000,downstream_metric=True)
