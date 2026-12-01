# WHY: Test output-layer row-space relationships and hidden-unit scaling using least squares between weight tensors only.
import numpy as np
H=np.load("/work/heads.npz");R=np.load("/work/reference.npz")
A1,A2=H["A1"],H["A2"];R1,R2=R["R1"],R["R2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
P=np.eye(12)-np.ones((12,12))/12
for j in range(10):
    B1=A1+H[f"D1_{j}"];B2=A2+H[f"D2_{j}"]
    print("\ncandidate",j)
    for label,T in [("source",A2),("reference",R2)]:
        M=np.linalg.lstsq(T.T,B2.T,rcond=None)[0].T
        print(label,"row-space residual",np.linalg.norm(B2-M@T))
    X=P@B2[:,:-1];Y=P@R2[:,:-1]
    scales=np.sum(X*Y,axis=0)/np.maximum(np.sum(Y*Y,axis=0),1e-30)
    resid=X-Y*scales
    print("column scaling resid",np.linalg.norm(resid),"scales quantiles",np.quantile(scales,[0,.1,.5,.9,1]))
    print("fc1 correspondingly scaled-reference residual",np.linalg.norm(B1*scales[:,None]-R1))
print("\nOutput edit row-space projections")
for j in (0,3,4,5,7,8,9):
    D=H[f"D2_{j}"]
    for label,T in [("source",A2),("reference",R2),("both",np.vstack([A2,R2]))]:
        proj=np.linalg.lstsq(T.T,D.T,rcond=None)[0].T@T
        print(j,label,np.linalg.norm(D-proj)/np.linalg.norm(D))
print("\nFirst-layer edit left-space projections onto output weights")
for j in range(10):
    D=H[f"D1_{j}"]
    for label,T in [("source",A2[:,:-1].T),("reference",R2[:,:-1].T)]:
        proj=T@np.linalg.lstsq(T,D,rcond=None)[0]
        print(j,label,np.linalg.norm(D-proj)/np.linalg.norm(D),end="; ")
    print()
