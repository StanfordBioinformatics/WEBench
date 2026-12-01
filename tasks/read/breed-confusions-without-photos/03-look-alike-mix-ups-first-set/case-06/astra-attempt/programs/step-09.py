# WHY: Test whether brightness and color rankings persist under a fixed family of regularized weight factorizations.
import numpy as np
from scipy.linalg import svd
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
groups=([0,1,3,7],[2,4,5,6])
mats={"fc1":w["fc1_w"]}
for i in range(2,7):
    a=w[f"conv{i}_w"].sum((2,3))
    if i==4:
        b=np.eye(96)
        for g in range(4): b[24*g:24*g+24,24*g:24*g+24]+=a[24*g:24*g+24]
        a=b
    mats[i]=a
decomp={k:svd(a,full_matrices=False) for k,a in mats.items()}
C=w["conv1_w"].sum((2,3))
texture=np.linalg.norm((w["conv1_w"]-w["conv1_w"].mean((2,3),keepdims=True)).reshape(32,-1),axis=1)
F=w["fc2_w"].copy()
for g in groups: F[g]-=F[g].mean(0)
out={}
for head in ("transpose","ridge"):
    print("\nHEAD",head)
    for scale in (.03,.1,.3,1,3,10,30):
        d=F.copy()
        for key in ("fc1",6,5,4,3,2):
            if key=="fc1" and head=="transpose":
                a=mats[key]
            else:
                u,s,vh=decomp[key]
                a=(u*(s/(s*s+scale*np.median(s)**2)))@vh
            d=d@a
            # Common normalization leaves within-quad directions and magnitudes intact.
            for g in groups:
                d[g]/=np.linalg.norm(d[g])+1e-12
        color=np.linalg.lstsq(C,d.T,rcond=None)[0].T
        brightness=color.sum(1)
        warmth=color[:,0]-color[:,2]
        out[head+"_"+str(scale)]=np.c_[brightness,warmth,d@texture]
        print("ridge",scale,
              "\n  brightness dogs",np.round(brightness[groups[0]],3),
              "cats",np.round(brightness[groups[1]],3),
              "\n  warmth     dogs",np.round(warmth[groups[0]],3),
              "cats",np.round(warmth[groups[1]],3),
              "\n  texture    dogs",np.round((d@texture)[groups[0]],3),
              "cats",np.round((d@texture)[groups[1]],3))
np.savez("/work/ridge_sensitivity.npz",**out)
