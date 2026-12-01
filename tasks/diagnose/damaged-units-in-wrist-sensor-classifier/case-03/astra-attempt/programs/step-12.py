# WHY: Check local computation facilities and calculate affine weight-product summaries, without processing inputs.
import numpy as np, shutil
for cmd in ["cc","gcc","g++"]:
    print(cmd,shutil.which(cmd))
D=np.load("/work/source.npz")
B=D["W2"]; C=D["W3"]; E=D["W4"]
Q=np.c_[B,D["b2"]]
R=C@Q
R[:,-1]+=D["b3"]
P=E@R
P[:,-1]+=D["b4"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Affine class-product column norms",np.linalg.norm(P,axis=0))
print("Weight-only bias correlations",np.corrcoef(P.T)[:12,12])
print("W2 row61 norm",np.linalg.norm(B[61]))
print("Linear-product geometry saved")
np.savez("/work/products.npz",B=B,R=R,P=P)
