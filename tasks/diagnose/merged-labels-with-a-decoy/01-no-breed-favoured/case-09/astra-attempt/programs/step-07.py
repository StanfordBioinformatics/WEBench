# WHY: Compare output-row means after a weight-only scale adjustment; no inputs, activations, or network behavior are used.
import numpy as np
D=np.load("/work/head.npz")
F=D["F"]
mean=F.mean(axis=1)
var=F.var(axis=1)
donors=np.array([1,2,11,3,4,9])
X=np.column_stack([np.ones(12),var])
coef=np.linalg.lstsq(X[donors],mean[donors],rcond=None)[0]
resid=mean-X@coef
np.set_printoptions(precision=6,suppress=True)
print("Donor-row weight-statistic line: intercept, variance coefficient",coef)
print("row: mean, variance, adjusted offset")
for i in range(12):
    print(i,round(mean[i],6),round(var[i],6),round(resid[i],6))
print("Donor residual RMS",np.sqrt(np.mean(resid[donors]**2)))
for name,ids in [("A",[0,5,7,10]),("B donors",[1,2,11]),("C donors",[3,4,9])]:
    print(name,"adjusted offsets",resid[ids])
