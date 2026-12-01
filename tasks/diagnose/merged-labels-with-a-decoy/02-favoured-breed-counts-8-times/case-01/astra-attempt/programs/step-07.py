# WHY: Assess robustness of weight-residual offsets using quantiles and coordinate resampling only.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc2_w"]; F=D["fc1_w"]
U,_,_=np.linalg.svd(F,full_matrices=False)
X=np.column_stack([np.ones(128),U[:,:8]])
coef=np.linalg.lstsq(X,A.T,rcond=None)[0]
signal=(U[:,:8]@coef[1:]).T
R=A-signal
print("unit: offset, residual q10/q25/median/q75/q90, negative fraction")
for j in range(12):
    print(j,round(coef[0,j],5),np.round(np.quantile(R[j],[.1,.25,.5,.75,.9]),5),round(np.mean(R[j]<0),4))
# Recompute the weight-only regression on resampled parameter coordinates.
rng=np.random.default_rng(20250301)
B=[]
for _ in range(2000):
    ix=rng.integers(0,128,128)
    B.append(np.linalg.lstsq(X[ix],A[:,ix].T,rcond=None)[0][0])
B=np.array(B)
groups=[[0,6,9],[2,7,10],[4,8,11]]
print("Coordinate-bootstrap intervals for non-leading group rows:")
for g in groups:
    z=B[:,g].mean(1)
    print(g,np.round(np.quantile(z,[.025,.5,.975]),5))
for g in groups[1:]:
    z=B[:,g].mean(1)-B[:,groups[0]].mean(1)
    print("group-minus-A",g,np.round(np.quantile(z,[.025,.5,.975]),5),
          "fraction below zero",round(np.mean(z<0),4))
np.savez("/work/head_structural_diagnostics.npz", intercepts=coef[0], residuals=R, bootstrap=B)
