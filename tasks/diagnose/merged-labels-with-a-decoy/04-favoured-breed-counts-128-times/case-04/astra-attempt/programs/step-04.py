# WHY: Examine output-weight distributions and cross-layer, within-group contrasts using weights only.
import numpy as np
from scipy.stats import skew
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("class, min, q80,q90,q95,q98,max, skew, counts > .08,.10,.12, < -.10")
for j,v in enumerate(V):
    print(j,np.r_[v.min(),np.quantile(v,[.8,.9,.95,.98]),v.max(),skew(v),
                   (v>.08).sum(),(v>.10).sum(),(v>.12).sum(),(v<-.10).sum()])
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
m=U.mean(1)
for group in groups:
    print("GROUP",group)
    vg=V[group]
    # A group's contrast removes weight shifts common to its four output rows.
    contrast=vg-vg.mean(0)
    for ii,j in enumerate(group):
        ids=np.argsort(contrast[ii])
        print("class",j,"contrast vs incoming mean corr",np.corrcoef(contrast[ii],m)[0,1],
              "contrast top32 V means",V[:,ids[-32:]].mean(1),
              "top32 incoming mean",m[ids[-32:]].mean())
    print("centered cosine")
    cv=vg-vg.mean(1,keepdims=True)
    print(cv@cv.T/np.outer(np.linalg.norm(cv,axis=1),np.linalg.norm(cv,axis=1)))
print("fc2 row mean vs fc1 row mean quartiles")
ids=np.argsort(m)
print(np.array([V[:,s].mean(1) for s in np.array_split(ids,8)]).T)
print("bias-corrected intercept fitting fc2 rows against leading fc1 left singular vectors")
Uc=U-U.mean(0)
L,S,R=np.linalg.svd(Uc,full_matrices=False)
for rank in [0,2,4,8,12,20,40,64]:
    X=np.c_[np.ones(128),L[:,:rank]]
    coef=np.linalg.lstsq(X,V.T,rcond=None)[0]
    print(rank,coef[0], "resid_sd",np.std(V.T-X@coef,axis=0))
