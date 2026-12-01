# WHY: Summarize saved weight-coefficient diagrams spatially; no network is run.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=2,suppress=True,linewidth=180)
D=np.load("/work/spatial_coefficients.npz")
K=np.asarray(W["conv1_w"])
dc=K.sum(axis=(2,3))
# A weight-only linear decoder for the three-dimensional DC subspace.
decoder=np.linalg.pinv(dc).T
flat=K.reshape(32,-1)
norm=np.linalg.norm(flat,axis=1)
acnorm=np.linalg.norm((K-K.mean(axis=(2,3),keepdims=True)).reshape(32,-1),axis=1)
def coarse(a):
    return a.reshape(a.shape[:-2]+(8,4,8,4)).mean(axis=(-3,-1))
for mode in ["linear","positive","positive_norm"]:
    C=D[mode+"_conv1_coeff"]
    C=C/np.linalg.norm(C.reshape(12,-1),axis=1)[:,None,None,None]
    M=np.einsum("uchw,cr->urhw",C,decoder)
    R=coarse(M)
    print("\n",mode,"DC-subspace coefficients: unit | whole RGB | middle RGB | top RGB | bottom RGB")
    for u in range(12):
        print(u,np.round(R[u].mean(axis=(1,2))*100,2),
              np.round(R[u,:,2:6,2:6].mean(axis=(1,2))*100,2),
              np.round(R[u,:,:3,2:6].mean(axis=(1,2))*100,2),
              np.round(R[u,:,5:,2:6].mean(axis=(1,2))*100,2))
    if mode=="positive_norm":
        # Remove across-unit common coefficients to expose differences.
        Z=R-R.mean(axis=0,keepdims=True)
        def ascii_map(m):
            m=m/(np.max(np.abs(m))+1e-15)
            chars=" .:-=+*#%@"
            ind=np.clip(np.round((m+1)*4.5).astype(int),0,9)
            return ["".join(chars[j] for j in row) for row in ind]
        for u in range(12):
            lum=Z[u].sum(axis=0)
            warm=Z[u,0]-Z[u,2]
            print("\nUNIT",u,"luminance / red-minus-blue (dark=negative, light=positive)")
            for a,b in zip(ascii_map(lum),ascii_map(warm)): print(a," ",b)
    Cmean=C.mean(axis=(2,3))
    F=np.column_stack([Cmean[:,[13,19]].sum(axis=1),
                       Cmean[:,[23,25]].sum(axis=1),
                       Cmean@acnorm])
    F=(F-F.mean(axis=0))/np.maximum(F.std(axis=0),1e-12)
    print("unit rows, columns blue-bright kernels / warm-bright kernels / AC kernel norm")
    print(F)
