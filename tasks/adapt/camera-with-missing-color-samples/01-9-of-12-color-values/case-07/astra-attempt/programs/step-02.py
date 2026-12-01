# WHY: Solve weight-only moment equations from conv1 filters and stored BN statistics.
# No images are generated and no network outputs or activations are computed.
import numpy as np
S = np.load("/work/source_arrays.npz")
K = S["conv1_w"].reshape(96,3,4)
v = S["bn1_var"]
m = S["bn1_mean"]

# Orthonormal 2x2 spatial modes: constant, horizontal, vertical, checkerboard.
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
F = np.einsum("ocs,ms->omc", K, H)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
groups = [[0],[1,2],[3]]
cols = []
for modes in groups:
    for i,j in pairs:
        cols.append(sum(F[:,m,i]*F[:,m,j]*(1 if i==j else 2) for m in modes))
A = np.stack(cols,axis=1)

mean_design = K.sum(axis=2)
mu = np.linalg.lstsq(mean_design,m,rcond=None)[0]
print("Estimated standardized RGB mean:", mu)
print("Mean equation relative residual:", np.linalg.norm(mean_design@mu-m)/np.linalg.norm(m))
print("Variance moment design condition:", np.linalg.cond(A))
models = {}
for label, power in [("absolute",0),("sqrt_relative",0.5),("relative",1)]:
    weights = (v+0.01)**(-power)
    coef = np.linalg.lstsq(A*weights[:,None],v*weights,rcond=None)[0]
    covs=[]
    for g in range(3):
        C=np.zeros((3,3))
        for t,(i,j) in enumerate(pairs):
            C[i,j]=C[j,i]=coef[g*6+t]
        covs.append(C)
    covs=np.array(covs)
    print("\n",label, "weighted relative residual",
          np.linalg.norm((A@coef-v)*weights)/np.linalg.norm(v*weights))
    for label2,C in zip(["DC","horizontal/vertical","checkerboard"],covs):
        print(label2,"\n",C,"\neigenvalues:",np.linalg.eigvalsh(C))
    models[label] = covs
np.savez("/work/patch_moments.npz", H=H, mu=mu, A=A,
         **models)
