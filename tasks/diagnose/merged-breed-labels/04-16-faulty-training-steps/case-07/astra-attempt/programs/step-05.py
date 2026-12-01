# WHY: Compare relabelling hypotheses using only output-weight means and variances, not network behavior.
import numpy as np
from scipy.optimize import lsq_linear
from itertools import product
D=np.load("/work/weights.npz")
A=D["fc2_w"]
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
choices=[[None]+g for g in groups]
mu=A.mean(1)
var=((A-mu[:,None])**2).sum(1)
results=[]
for cfg in product(*choices):
    if cfg==(None,None,None): continue
    receiver=np.zeros(12); removed=np.zeros(12)
    for g,c in zip(groups,cfg):
        if c is not None:
            receiver[c]=1
            removed[g]=1; removed[c]=0
    # Base row means may decrease with centered squared norm.
    # Fine-tune receivers shift up; removed rows shift down.
    X=np.stack([np.ones(12),-var,receiver,-removed],axis=1)
    sol=lsq_linear(X,mu,bounds=([-np.inf,0,.003,.003],[np.inf,.2,.018,.018]),tol=1e-12)
    res=mu-X@sol.x
    results.append((float(res@res),cfg,sol.x,res))
results.sort(key=lambda t:t[0])
print("Top weight-statistic hypotheses: (A receiver, B receiver, C receiver); None = healthy")
for score,cfg,coef,res in results[:15]:
    print(cfg,"RMS",np.sqrt(score/12),"parameters [base, norm correction, receiver shift, removal shift]",coef)
print("Best residuals by output:",results[0][3])
print("Variance-corrected means under best hypothesis:",mu+results[0][2][1]*var)
print("All configurations with A=6 and B=1:")
for score,cfg,coef,res in results:
    if cfg[:2]==(6,1):
        print(cfg,"RMS",np.sqrt(score/12),"parameters",coef)
np.savez("/work/weight_summary.npz",mean=mu,centered_squared_norm=var)
