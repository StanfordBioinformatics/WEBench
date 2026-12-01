# WHY: Inspect products and centering directions of the head weights before fixing the final algebraic design.
import numpy as np, sys
sys.path.insert(0,"/work")
from weight_design import *
s=np.load("/work/source_weights.npz"); t=np.load("/work/tail_design.npz"); m=np.load("/work/centering.npz")
h=t["head"]; mu6=np.full(128,float(np.mean(m["m5"])))
print("head row sums",np.round(h.sum(1),3))
print("head uniform-centering contraction",np.round(h@mu6+t["head_b"],3))
print("head singular values",np.round(np.linalg.svd(h,compute_uv=False),3))
k6=boundary_dc(s["conv6_w"],8)
beta6=s["conv6_b"]+k6@m["m5"]
print("conv6 affine-centering residual quantiles",np.round(np.quantile(beta6,[0,.1,.5,.9,1]),4))
print("class path singular values",np.round(np.linalg.svd(.5*h@t["tail"].sum((2,3)),compute_uv=False),3))
print("conv6 row-norm quantiles",np.round(np.quantile(np.linalg.norm(s["conv6_w"].reshape(128,-1),axis=1),[0,.1,.5,.9,1]),3))
