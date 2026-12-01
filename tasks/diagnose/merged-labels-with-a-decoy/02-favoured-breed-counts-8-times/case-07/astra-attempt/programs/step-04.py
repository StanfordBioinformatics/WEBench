# WHY: Analyze alignment between the two head weight matrices, without computing activations for any input.
import numpy as np
D=np.load("/work/head.npz"); F=D["F"]; U=D["U"]; v=D["v"]; b=D["b"]
np.set_printoptions(precision=5,suppress=True)
z=U.mean(axis=1)
print("Correlation of output rows with fc1 row means:")
print(np.array([np.corrcoef(F[c],z)[0,1] for c in range(12)]))
print("Weight product fc2 @ fc1: row means, norms")
P=F@U
print(np.stack([P.mean(axis=1),np.linalg.norm(P,axis=1)],axis=1))
X=np.c_[np.ones(128),F.T]
for lam in [0, .01, .05, .2, 1.]:
    penalty=np.diag([0]+[lam]*12)
    coef=np.linalg.solve(X.T@X+penalty,X.T@z)
    print("ridge",lam, "intercept",coef[0],"weight-alignment coefficients",coef[1:])
print("Output-weight skewness:")
Fc=F-F.mean(axis=1,keepdims=True)
print((Fc**3).mean(axis=1)/F.std(axis=1)**3)
print("Quantiles divided by row std:")
print(np.quantile(F,[.05,.25,.5,.75,.95],axis=1).T/F.std(axis=1)[:,None])
print("Counts above thresholds .06,.08,.10,.12:")
print(np.stack([(F>t).sum(axis=1) for t in [.06,.08,.1,.12]],axis=1))
print("Counts below thresholds -.08,-.12,-.16:")
print(np.stack([(F<t).sum(axis=1) for t in [-.08,-.12,-.16]],axis=1))
