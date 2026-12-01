# WHY: Solve moment equations using only supplied weight tensors and BN statistics.
# This does not evaluate a network on any image or fit to examples/EXECUTE results.
import numpy as np
from scipy.optimize import lsq_linear

D = np.load("/work/source_arrays.npz")
K = D["conv1_w"].reshape(96,12)
mu12, *_ = np.linalg.lstsq(K, D["bn1_mean"], rcond=None)
Ks = D["conv1_w"].sum(axis=(2,3))
mu3, *_ = np.linalg.lstsq(Ks, D["bn1_mean"], rcond=None)
print("mean RGB, standardized:", mu3, "raw:", .5+.25*mu3)
print("mean per site:\n", mu12.reshape(3,2,2))
print("mean relative residual, full / stationary:",
      np.linalg.norm(K@mu12-D["bn1_mean"])/np.linalg.norm(D["bn1_mean"]),
      np.linalg.norm(Ks@mu3-D["bn1_mean"])/np.linalg.norm(D["bn1_mean"]))

# Haar basis on the four sites, and independent 3x3 colour covariances per mode.
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
T = np.kron(np.eye(3),H)
KH = K @ T.T
pairs = [(i,j) for i in range(3) for j in range(i,3)]
basis = []
for s in range(4):
    for c,d in pairs:
        B = np.zeros((12,12))
        B[c*4+s,d*4+s] = 1
        B[d*4+s,c*4+s] = 1
        basis.append(T.T@B@T)
B = np.stack(basis)
design = np.einsum("oi,kij,oj->ok", K, B, K)
v = D["bn1_var"]
sol = np.linalg.lstsq(design, v, rcond=None)[0]
C = np.einsum("k,kij->ij",sol,B)
CH = T@C@T.T
print("Haar moment residual absolute/relative:",
      np.linalg.norm(design@sol-v),np.linalg.norm(design@sol-v)/np.linalg.norm(v))
for s in range(4):
    Cs = CH[np.ix_(np.arange(3)*4+s,np.arange(3)*4+s)]
    print("mode",s, "cov:\n", Cs, "\neig:", np.linalg.eigvalsh(Cs))
print("relative residual quantiles:",
      np.percentile((design@sol-v)/v,[0,5,25,50,75,95,100]))
print("BN scale-invariant fit:")
# Relative weighting prevents high-variance filters dominating the moment recovery.
weight = 1/np.maximum(v,.02)
solr = np.linalg.lstsq(design*weight[:,None],v*weight,rcond=None)[0]
Cr = np.einsum("k,kij->ij",solr,B)
CHr = T@Cr@T.T
for s in range(4):
    Cs = CHr[np.ix_(np.arange(3)*4+s,np.arange(3)*4+s)]
    print("relative mode",s,"cov:\n", Cs,"\neig:",np.linalg.eigvalsh(Cs))
print("relative residual quantiles:",
      np.percentile((design@solr-v)/v,[0,5,25,50,75,95,100]))
np.savez("/work/moments.npz", mu3=mu3, mu12=mu12, C=C, Cr=Cr, T=T,
         basis=B, design=design)
