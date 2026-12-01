# WHY: Decompose output-weight residuals against first-layer subspaces and estimate known-group offsets by weight-only least squares.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
src=np.array([0,4,5,6,8,11]); target=np.array([3,9]); safe=np.array([1,2,7,10])
H=np.eye(12)-np.ones((12,12))/12
u,s,v=np.linalg.svd(A,full_matrices=False)
J=np.zeros((12,2)); J[src,0]=1; J[target,1]=1
J=H@J
r=B[target].mean(0)-B[src].mean(0)
for k in [6,8,10,12,16,24]:
    P=u[:,:k]@u[:,:k].T; R=np.eye(128)-P
    Z=H@B@R
    zu,zs,zv=np.linalg.svd(Z,full_matrices=False)
    print("\nrank",k,"residual singulars",zs[:6])
    print("leading class vector",zu[:,0])
    print("leading hidden mean/std/r-correlation",zv[0].mean(),zv[0].std(),np.corrcoef(zv[0],r)[0,1])
    rp=r@R
    print("drift residual percentiles",np.percentile(rp,[0,10,25,50,75,90,100]),"mean",rp.mean())
    for pname,p in [("ones",np.ones(128)),("norm",np.clip((np.linalg.norm(B,axis=0)-.17)/.18,0,1)),
                    ("rperp",rp),("rperp_pos",np.maximum(rp,0))]:
        pr=p@R
        T=np.einsum("ic,j->cij",J,pr).reshape(2,-1).T
        coef=np.linalg.lstsq(T,-Z.reshape(-1),rcond=None)[0]
        print(pname,"correction coefficients",coef,"average corrections",coef*p.mean(),
              "remaining residual",np.linalg.norm(Z+J@coef[:,None]*pr[None,:]))
