# WHY: Save the supplied arrays and inspect first-layer weights and stored BN moments;
# no images, network outputs, or activations are computed.
import numpy as np
np.set_printoptions(precision=5, suppress=True)
np.savez("/work/source_arrays.npz", **{k: np.array(v) for k,v in W.items()})
K = np.asarray(W["conv1_w"])
print("conv1 norm", np.linalg.norm(K))
print("conv1 RGB norms", np.sqrt(np.sum(K*K, axis=(0,2,3))))
for i in range(1,7):
    for suffix in ["g","b","mean","var"]:
        x = np.asarray(W[f"bn{i}_{suffix}"])
        print(f"bn{i}_{suffix}: min/median/max", np.min(x), np.median(x), np.max(x))
A = K.reshape(96,12)
mu = np.linalg.lstsq(A, W["bn1_mean"], rcond=None)[0]
print("LS patch mean (standardised RGB):\n", mu.reshape(3,2,2))
print("mean relative residual",
      np.linalg.norm(A@mu-W["bn1_mean"])/np.linalg.norm(W["bn1_mean"]))
pairs = [(i,j) for i in range(12) for j in range(i,12)]
B = np.stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
s = np.linalg.svd(B, compute_uv=False)
print("covariance system singular range", s[0], s[-1])
coef = np.linalg.lstsq(B, W["bn1_var"], rcond=None)[0]
C = np.zeros((12,12))
for value,(i,j) in zip(coef,pairs):
    C[i,j]=C[j,i]=value
print("unconstrained covariance eigenvalues", np.linalg.eigvalsh(C))
print("covariance relative residual",
      np.linalg.norm(B@coef-W["bn1_var"])/np.linalg.norm(W["bn1_var"]))
print("unconstrained covariance:\n", C)
