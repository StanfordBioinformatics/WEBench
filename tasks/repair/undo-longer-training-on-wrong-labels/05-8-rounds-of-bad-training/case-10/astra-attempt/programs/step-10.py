# WHY: Test robustness of parameter-space fine directions to the spectral cutoff; no network is evaluated.
import numpy as np
from scipy.linalg import null_space
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
C=np.load("/work/weight_geometry.npz")["C"]
F=np.load("/work/decomposition.npz")["F"]
T=np.load("/work/template_geometry.npz")["soft"]
Aw=A[:,:128]; Bw=B[:,:128]
P=np.array([1,2,3,8,9,10]); M=np.array([0,4,5,6,7,11])
H=np.eye(128)-np.ones((128,128))/128
uC,sC,vC=np.linalg.svd(H@C,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("centered trunk spectrum",sC[:24])
for k in [10,11,12,13,14,16,20]:
    Q=uC[:,:k]
    coarse=(Bw[P]-Bw[P].mean(0))@Aw@Q
    Qf=Q@null_space(coarse)
    Df=F@Bw@Aw@Qf
    ud,sd,vd=np.linalg.svd(Df,full_matrices=False)
    Tf=F@T@Qf
    print("k",k,"fine singulars",sd)
    print("  template diagonal",np.diag(ud.T@Tf@vd.T),
          "cosine",np.sum(Tf*Df)/np.linalg.norm(Tf)/np.linalg.norm(Df))
    # Rank-six incoming restoration along the strongest residual fine directions.
    R=Qf@vd[:min(6,vd.shape[0])].T
    change=0.5*Aw@R@R.T
    print("  modest incoming edit frob",np.linalg.norm(change),
          "max entry",np.max(np.abs(change)),
          "relative row change median/max",
          np.percentile(np.linalg.norm(change,axis=1)/np.linalg.norm(Aw,axis=1),[50,100]))
    print("  coarse weight-product discrepancy",
          np.linalg.norm((Bw[P]-Bw[P].mean(0))@change))
