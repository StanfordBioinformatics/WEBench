# WHY: Compare output-row geometry using weight statistics and LPs over nonnegative directions, not network inputs or activations.
import numpy as np
from scipy.optimize import linprog
F = W["fc2_w"]
print("Column-maximum counts:", np.bincount(F.argmax(axis=0),minlength=12))
print("Class: maximum coordinate advantage; best normalized nonnegative separation")
for j in range(12):
    others=[k for k in range(12) if k!=j]
    coord=(F[j]-F[others].max(axis=0)).max()
    # Maximize t subject to (F[j]-F[k]) @ d >= t,
    # d >= 0 and sum(d)=1. This is a geometric comparison of weight rows.
    A=np.c_[F[others]-F[j],np.ones(11)]
    sol=linprog(np.r_[np.zeros(128),-1.],
                A_ub=A,b_ub=np.zeros(11),
                A_eq=np.r_[np.ones(128),0.][None,:],b_eq=[1.],
                bounds=[(0,None)]*128+[(None,None)],method="highs")
    print(j, round(coord,6), round(-sol.fun,6) if sol.success else sol.message)
print("Within-group row geometry:")
for ids in [[0,1,3,10],[2,4,7,9],[5,6,8,11]]:
    print(ids)
    for j in ids:
        rest=[k for k in ids if k!=j]
        diff=F[j]-F[rest].mean(axis=0)
        print(j, "mean",round(diff.mean(),5),"norm",round(np.linalg.norm(diff),5),
              "fraction beating group peers",
              np.round([(F[j]>F[k]).mean() for k in rest],3))
