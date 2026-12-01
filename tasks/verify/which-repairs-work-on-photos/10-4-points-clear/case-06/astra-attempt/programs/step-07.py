# WHY: Measure within-group weight geometry and common-mode edits using matrix operations only.
import numpy as np
D=np.load("/work/head_analysis.npz")
A,B,dA,dB=[D[k] for k in ("A","B","dA","dB")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
G=np.zeros((12,12))
for g in groups:
    G[np.ix_(g,g)]=np.eye(4)-np.ones((4,4))/4
def cos(x,y): return np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)
fullA=A+dA[1]/.66
fullB=B+dB[1]/.66
print("extrapolated family1 fc1 row mean std",np.std(fullA[:,:128].mean(1)))
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+dA[j]
    b=B if j==-1 else B+dB[j]
    means=a[:,:128].mean(1)
    refmeans=fullA[:,:128].mean(1)
    C=(G@b)[:,:128]@a
    R=(G@fullB)[:,:128]@fullA
    # Remove common-feature directions from the matrix product.
    Ccent=C[:,:128]-C[:,:128].mean(1,keepdims=True)
    Rcent=R[:,:128]-R[:,:128].mean(1,keepdims=True)
    Bcontrast=G@b
    Bc=Bcontrast[:,:128]-Bcontrast[:,:128].mean(1,keepdims=True)
    Bref=G@fullB
    Br=Bref[:,:128]-Bref[:,:128].mean(1,keepdims=True)
    print("\n",j,"fc1 mean-to-family1 error",np.linalg.norm(means-refmeans),
          "cos",cos(means,refmeans) if np.linalg.norm(means)>1e-12 else "zero")
    print("fc2 within-group directional cos",cos(Bc,Br),
          "relative error",np.linalg.norm(Bc-Br)/np.linalg.norm(Br))
    print("fused within-group directional cos",cos(Ccent,Rcent),
          "relative error",np.linalg.norm(Ccent-Rcent)/np.linalg.norm(Rcent))
    print("output within-group feature means",Bcontrast[:,:128].mean(1))
    print("fc1 globally nonpositive rows",np.flatnonzero((a<=0).all(1)))
    print("fc1 row means quantiles",np.quantile(means,[0,.1,.25,.5,.75,.9,1]))
