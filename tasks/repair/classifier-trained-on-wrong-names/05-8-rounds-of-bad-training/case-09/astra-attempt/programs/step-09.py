# WHY: Test residual weight-space nuisance alignments against unaffected within-group weight contrasts.
import numpy as np
from scipy.linalg import orth
np.set_printoptions(precision=5,suppress=True,linewidth=190)
D=np.load("/work/head_geometry.npz"); C=D["C"]
Cu=C[[0,1,3,4,6,7]]
lost=[0,1,2,3,4,5,8,10,11];kept=[6,7,9]
A0=np.column_stack([W["fc1_w"],W["fc1_b"]]); B0=np.asarray(W["fc2_w"])
for name in ["source","output_projection","joint_half","joint_full"]:
    if name=="source":
        A=A0.copy(); B=B0.copy()
    else:
        f=np.load("/work/"+name+".npz")
        A=A0+f["U1"]@f["V1"].T
        B=B0+(f["U2"]@f["V2"].T)[:,:128]
    aw=A[:,:128]; m=aw.mean(1); centered=aw-m[:,None]
    q=B[kept].mean(0)-B[lost].mean(0)
    Q=orth(np.column_stack([np.ones(128),B0.mean(0),m]))
    stats={
        "row_mean_squared":m**2,
        "row_mean_cubed":m**3,
        "row_weight_norm":np.linalg.norm(aw,axis=1),
        "row_weight_variance":np.mean(centered**2,axis=1),
        "row_positive_weight_fraction":np.mean(aw>0,axis=1),
        "row_weight_skew":np.mean(centered**3,axis=1),
        "fc1_bias":A[:,-1],
    }
    print("\n",name)
    for k,z in stats.items():
        z=z-Q@(Q.T@z)
        if np.linalg.norm(z)<1e-12:continue
        z/=np.linalg.norm(z)
        observed=q@z
        baseline=np.sqrt(4/9*np.mean((Cu@B@z)**2))
        print(k,"q projection",observed,"baseline RMS",baseline,"ratio",observed/max(baseline,1e-12))
