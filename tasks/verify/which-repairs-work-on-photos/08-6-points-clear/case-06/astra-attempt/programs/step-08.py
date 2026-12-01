# WHY: Fit weight matrices to other supplied weight matrices and fixed row-centering directions only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Z=np.load("/work/heads.npz")
H1,H2,D1,D2=[Z[k] for k in ("H1","H2","D1","D2")]
ones=np.r_[np.ones(128),0.]
bias=np.r_[np.zeros(128),1.]
X=np.vstack([H2,ones,bias])
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
for j in range(10):
    coef=np.linalg.lstsq(X.T,D2[j].T,rcond=None)[0].T
    residual=D2[j]-coef@X
    print(j, "D2 residual from source rowspace + constants:",np.linalg.norm(residual),
          "fraction",np.linalg.norm(residual)/np.linalg.norm(D2[j]))
    if j in (1,5):
        print("source mixing coefficients\n",coef[:,:12])
        print("constant-weight and bias coefficients\n",coef[:,12:])
for j in (-1,0,1,2,3,4,5,7,8,9):
    A=H1 if j<0 else H1+D1[j]
    B=H2 if j<0 else H2+D2[j]
    print("\nCandidate",j)
    for g in groups:
        contrast=B[g[0]]-B[g[1:]].mean(axis=0)
        print("group",g, "mean coefficient",contrast[:-1].mean(),
              "bias contrast",contrast[-1],
              "positive coefficient fraction",np.mean(contrast[:-1]>0),
              "contrast times A Frobenius",np.linalg.norm(contrast[:-1]@A))
