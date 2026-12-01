# WHY: Compare filter norms across several weight-only metrics to assess scale sensitivity.
import sys, numpy as np
sys.path.insert(0,"/work")
from tensor_factor import TensorFactor
fac=TensorFactor()
geo=np.load("/work/geometry.npz"); sg=np.load("/work/spatial_geometry.npz")
metrics={"isotropic":geo["Ciso"],"upstream":geo["Cup"],"composed65":sg["C65"],"composed654":sg["C654"]}
for name,C in metrics.items():
    ii=np.triu_indices(128,1)
    print(name,"off-diagonal quantiles",np.quantile(C[ii],[.01,.1,.5,.9,.99]))
for seed in [0,2]:
    x=np.load(f"/work/factor_seed{seed}.npz")["x"]
    V,_,_=fac.unpack(x); A=V@fac.Ui
    print("seed",seed)
    for name,C in metrics.items():
        scales=np.sqrt(np.einsum("ij,jk,ik->i",A,C,A))
        print(name,"filter scale quantiles",np.quantile(scales,[0,.1,.5,.9,1]))
