# WHY: Inspect quadratic coefficient norms of source and adapted two-layer kernel paths.
import numpy as np
z=np.load("/work/source_weights.npz")
c=np.load("/work/analytic_finite.npz")
m=np.load("/work/finite_kernel_metric.npz")
L=z["conv2_w"].reshape(64,480).T
K=c["conv2_w"].reshape(64,480).T
for mix in [0.,.5,1.]:
    Es=np.einsum("ao,ab,bo->o",L,mix*m["Q"]+m["Qi"],L)
    Ep=np.einsum("ao,ab,bo->o",K,mix*m["G"]+m["Gi"],K)
    ratio=np.sqrt(Es/Ep)
    print("coherent weight",mix,"norm-ratio percentiles",np.percentile(ratio,[0,10,25,50,75,90,100]),
          "global ratio",np.sqrt(Es.sum()/Ep.sum()))
print("conv2 coefficient norm ratio",np.linalg.norm(K)/np.linalg.norm(L))
print("unchanged tensor names",[name for name in c.files if np.array_equal(c[name],z[name])])
