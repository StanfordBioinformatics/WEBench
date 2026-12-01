# WHY: Analyze distributions and spectra of weight residuals against the reconstructed second-layer reference.
import numpy as np
from scipy.stats import kurtosis, skew
Z=np.load("/work/heads.npz"); A,B=Z["A"],Z["B"]
R=1.25*Z["D2_5"]
T=B+R
np.set_printoptions(precision=6,suppress=True,linewidth=170)
for j,sc in [(4,1/1.65),(7,1.),(0,1.),(1,1.),(3,1.),(8,1.)]:
    D=Z[f"D2_{j}"].copy()*sc
    if j==7:D[[0,1,4,5,6,7,9,11]]/=0.24375
    if j==8:D[[6,7,9,11]]/=0.9125
    E=D-R
    F=E.ravel()
    print(j,"norm",np.linalg.norm(E),"mean/std",np.mean(F),np.std(F),"skew/kurtosis",skew(F),kurtosis(F,fisher=False),
          "correlation with R",np.sum(E*R)/np.linalg.norm(E)/np.linalg.norm(R))
    print("row std",np.std(E,axis=1),"singulars",np.linalg.svd(E,compute_uv=False))
print("Recovered reference row norms",np.linalg.norm(T[:,:128],axis=1))
print("Reference column-mean norm",np.linalg.norm(T.mean(axis=0)))
print("Reference full singulars",np.linalg.svd(T,compute_uv=False))
# Check whether candidate edits are combinations of reference/source rows plus a few new directions.
for j in [0,1,3,4,5,6,7,8,9]:
    D=Z[f"D2_{j}"]
    P=np.vstack([B,T])
    Q=np.linalg.svd(P,full_matrices=False)[2]
    E=D-D@Q.T@Q
    print(j,"D2 outside source/reference rowspace",np.linalg.norm(E),
          "spectra",np.linalg.svd(E,compute_uv=False)[:6])
np.savez("/work/reference.npz",A_approx=A+Z["D1_5"],B_reference=T)
