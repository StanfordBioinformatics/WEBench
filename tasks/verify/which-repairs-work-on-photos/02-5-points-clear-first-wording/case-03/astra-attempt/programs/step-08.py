# WHY: Inspect signs and row statistics of weights, and certify globally inactive head units on g >= 0 when all row coefficients and bias are nonpositive.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
units=[36,76,82,60,112,35,7,105,87,113,117,81,61,100,89]
for name in ["A","A0","A1","A2","A3","A4","A6","A7","A8","A9"]:
    X=H[name]
    print("\n",name)
    print("unit, row sum, row norm, bias, min, max, positive coefficient count")
    for u in units:
        x=X[u,:128]
        print(u,round(x.sum(),5),round(np.linalg.norm(x),5),round(X[u,-1],5),
              round(x.min(),5),round(x.max(),5),int(np.count_nonzero(x>0)))
    dead=np.flatnonzero(np.max(X,axis=1)<=0)
    print("globally inactive units",dead)
print("\nSource output weights at key columns",B[:,units[:6]])
