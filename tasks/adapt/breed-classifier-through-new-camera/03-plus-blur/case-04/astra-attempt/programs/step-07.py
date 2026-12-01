# WHY: Inspect covariance-weighted filter norms using weights only, without inferring individual activations.
import numpy as np
z=np.load("/work/original.npz")
q=np.load("/work/operator_grams.npz")["Q"]
K=z["conv1_w"].reshape(32,3,15)
for rho in (0.8,0.9,0.97):
    C=rho*np.ones((3,3))+(1-rho)*np.eye(3)
    v=np.einsum("bci,cd,ij,bdj->b",K,C,q,K)
    print("RGB correlation",rho,"filter squared norms",np.round(v,3))
    print("log-norm spread",np.std(np.log(v)), "median",np.median(v))
# Inspect RGB sums and their spatial high-pass energy in the unusually large filters.
for i in (16,19,31,25):
    print("filter",i,"summed RGB spatial kernel:\n",K[i].sum(0).reshape(3,5))
