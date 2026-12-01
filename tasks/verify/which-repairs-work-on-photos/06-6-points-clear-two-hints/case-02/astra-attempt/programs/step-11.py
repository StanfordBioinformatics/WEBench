# WHY: Compare candidates against a weight-derived reference using matrix products and row statistics only.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz"); A=Z["A"]; B=Z["B"]
H1=A+Z["D1_2"]
H2=B+Z["D2_6"]/.875
print("Reference fc2 float32 maximum discrepancy:",np.max(np.abs(H2-H2.astype(np.float32).astype(float))))
np.savez("/work/reference.npz",H1=H1,H2=H2)
mH=H1[:,:-1].mean(1)
print("Reference fc1 mean range/norm",mH.min(),mH.max(),np.linalg.norm(mH))
print("j: fc1 mean error, fc1 centered error, fc1 bias error, fc2 weight error, fc2 bias error")
for j in [-1]+list(range(10)):
    Aj=A if j<0 else A+Z[f"D1_{j}"]
    Bj=B if j<0 else B+Z[f"D2_{j}"]
    E=Aj-H1;F=Bj-H2
    print(j,np.round([np.linalg.norm(E[:,:-1].mean(1)),
                      np.linalg.norm(E[:,:-1]-E[:,:-1].mean(1)[:,None]),
                      np.linalg.norm(E[:,-1]),
                      np.linalg.norm(F[:,:-1]),np.linalg.norm(F[:,-1])],6))
def center(X):
    return X-X.mean(axis=0,keepdims=True)
partitions={"all":np.ones(128,dtype=bool),"positive reference means":mH>0,
            "top half reference means":mH>np.median(mH),
            "negative reference means":mH<0}
for name,mask in partitions.items():
    print("\nWeight product partition:",name,"count",mask.sum())
    EH=center(H2[:,:-1][:,mask]@H1[mask,:-1])
    SH=center(B[:,:-1][:,mask]@A[mask,:-1])
    fault=SH-EH
    fm=fault.mean(1)
    print("source product difference norm",np.linalg.norm(fault),"DC norm",np.linalg.norm(fm))
    for j in range(10):
        Aj=A+Z[f"D1_{j}"]; Bj=B+Z[f"D2_{j}"]
        E=center(Bj[:,:-1][:,mask]@Aj[mask,:-1])-EH
        em=E.mean(1)
        print(j,"product error ratio",np.linalg.norm(E)/np.linalg.norm(fault),
              "DC error ratio",np.linalg.norm(em)/np.linalg.norm(fm),
              "DC fault-direction coefficient",em@fm/(fm@fm))
