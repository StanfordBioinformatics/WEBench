# WHY: Identify globally linear ReLUs on g >= 0 and compute their combined affine maps from weights only.
import numpy as np
Z=np.load("/work/source_weights.npz")
for X in ("A","B"):
    U=Z[X+"_fc1_w"]; b=Z[X+"_fc1_b"]; V=Z[X+"_fc2_w"]
    linear=(U>=0).all(axis=1)&(b>=0)
    nonlin=np.where(~linear)[0]
    print("\n",X,"linear count",linear.sum(),"nonlinear count",len(nonlin))
    print("nonlinear indices",nonlin)
    print("nonnegative U but negative bias",np.where((U>=0).all(axis=1)&(b<0))[0])
    print("nonlinear bias",b[nonlin])
    print("linear weight minimum",U[linear].min(),"linear bias minimum",b[linear].min())
    M=V[:,linear]@U[linear]
    d=V[:,linear]@b[linear]+Z[X+"_fc2_b"]
    Mc=M-M.mean(axis=0,keepdims=True)
    print("linear output map range",M.min(),M.max())
    print("centered linear-map singular values",np.linalg.svd(Mc,compute_uv=False))
    print("linear output affine bias",d)
    print("nonlinear output column sums",V[:,nonlin].sum(axis=0))
