# WHY: Infer stationary 2x2 input moments from conv1 weights and stored BN parameters only.
# No images, network outputs, or hidden activations are computed.
import numpy as np
from scipy.optimize import lsq_linear
S = np.load("/work/source_arrays.npz")
V = S["conv1_w"].reshape(96,12)
H = np.array([[1,1,1,1], [1,-1,1,-1], [1,1,-1,-1], [1,-1,-1,1]],float)/2
F = np.einsum("ocp,mp->omc", V.reshape(96,3,4),H)
pairs=[(i,j) for i in range(3) for j in range(i,3)]
D=np.stack([F[:,m,i]*F[:,m,j]*(1 if i==j else 2)
            for m in range(4) for i,j in pairs],axis=1)
mu=np.linalg.lstsq(V.reshape(96,3,4).sum(axis=2), S["bn1_mean"],rcond=None)[0]
mean_res=V.reshape(96,3,4).sum(axis=2)@mu-S["bn1_mean"]
print("estimated RGB mean, standardized",mu, "raw",.5+.25*mu)
print("BN mean residual RMS / total RMS",np.sqrt(np.mean(mean_res**2)),np.sqrt(np.mean(S["bn1_mean"]**2)))
print("moment-system singular values",np.linalg.svd(D,compute_uv=False))
for name,wt in [("unweighted",np.ones(96)), ("relative",1/np.maximum(S["bn1_var"],.01)),
                ("sqrt_relative",1/np.sqrt(np.maximum(S["bn1_var"],.01)))]:
    b=np.linalg.lstsq(D*wt[:,None],S["bn1_var"]*wt,rcond=None)[0]
    Q=np.zeros((4,3,3))
    for m in range(4):
        for z,(i,j) in enumerate(pairs):
            Q[m,i,j]=Q[m,j,i]=b[6*m+z]
    pred=D@b
    print("\n",name)
    print("mode covariances (DC, horizontal, vertical, diagonal):\n",Q)
    print("eigenvalues",np.linalg.eigvalsh(Q))
    print("absolute residual RMS",np.sqrt(np.mean((pred-S["bn1_var"])**2)))
    print("relative residual median, 90th",np.percentile(np.abs(pred-S["bn1_var"])/S["bn1_var"],[50,90]))
    np.save("/work/cov_modes_"+name+".npy",Q)
np.save("/work/input_mean.npy",mu)
np.save("/work/spatial_modes.npy",H)
