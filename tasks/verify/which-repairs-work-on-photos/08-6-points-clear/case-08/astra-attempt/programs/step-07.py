# WHY: Recover linear relationships among weight tensors and quantify row mixing; no behavior fitting.
import numpy as np
from fractions import Fraction
z=np.load("/work/heads.npz")
A,B=z["A"],z["B"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in (1,6):
    Y=B+z[f"D2_{j}"]
    R=Y[:,:128]@np.linalg.pinv(B[:,:128])
    print("candidate",j,"output row transform\n",R)
    print("residual norm",np.linalg.norm(Y[:,:128]-R@B[:,:128]))
    print("bias residual",Y[:,-1]-R@B[:,-1])
# Fit whether cand2 is a small mixture of rows of cand9, ignoring known bias shifts.
X=B+z["D2_9"];Y=B+z["D2_2"]
for i,k in [(8,11),(11,8)]:
    t=np.dot(Y[i,:128]-X[i,:128],X[k,:128]-X[i,:128])/np.sum((X[k,:128]-X[i,:128])**2)
    r=Y[i,:128]-((1-t)*X[i,:128]+t*X[k,:128])
    print("cand2 row mixture",i,k,"amount",t,"residual",np.linalg.norm(r))
    print("fraction",Fraction(float(t)).limit_denominator(10000))
for j,k in [(0,8),(3,5)]:
    D=z[f"D1_{j}"];E=z[f"D1_{k}"]
    c=np.sum(D*E)/np.sum(D*D)
    print("first layer scale",j,k,c,Fraction(float(c)).limit_denominator(100000))
# Compare each candidate's output class contrasts to the approximate-restoration family.
C=np.eye(12)-np.ones((12,12))/12
Br=C@(B+z["D2_2"])
for j in range(10):
    Bj=C@(B+z[f"D2_{j}"])
    cos=np.sum(Bj*Br,axis=1)/(np.linalg.norm(Bj,axis=1)*np.linalg.norm(Br,axis=1))
    print("class contrast cosines",j,cos)
