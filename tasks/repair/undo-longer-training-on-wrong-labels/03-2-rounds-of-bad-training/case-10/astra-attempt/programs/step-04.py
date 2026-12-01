# WHY: Compare merge-direction weight correlations with controls and estimate the shape of the shared drift.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
am=A.mean(1)
contrasts={
 "catmerge": B[1]-B[[0,4,7]].mean(0),
 "dogmerge": B[9]-B[[5,6,11]].mean(0),
 "catdog": B[[0,1,4,7]].mean(0)-B[[5,6,9,11]].mean(0),
 "Bombay-Russian":B[2]-B[8],
 "British-Sphynx":B[3]-B[10],
 "Abyss-Maine":B[0]-B[7],
 "Pyrenees-Wheaten":B[5]-B[11],
}
for name,d in contrasts.items():
    coef=np.linalg.lstsq(np.column_stack([np.ones(128),d]),A,rcond=None)[0][1]
    print(name,"corr",np.corrcoef(am,d)[0,1],"coef mean,std,quantiles",coef.mean(),coef.std(),np.quantile(coef,[0,.1,.5,.9,1]))
    idx=np.argsort(d)
    print("bins [dmean, Amean, count]",[(round(d[ids].mean(),5),round(am[ids].mean(),5),len(ids)) for ids in np.array_split(idx,8)])
D=np.column_stack([contrasts["catmerge"],contrasts["dogmerge"]])
X=np.column_stack([np.ones(128),D])
C=np.linalg.lstsq(X,A,rcond=None)[0]
print("joint coefficient matrix rows 0,cat,dog mean and quantiles")
print(np.column_stack([C.mean(1),C.std(1),np.quantile(C,[.1,.5,.9],axis=1).T]))
print("cat/dog coefficients corr",np.corrcoef(C[1:]))
# This is a statistical fit to weight entries, not examples or network behavior.
def f(p):
    mu,t,k1,k2,offset=p
    return mu+t*np.tanh(k1*D[:,0]+k2*D[:,1]+offset)
r=least_squares(lambda p:f(p)-am,[-.007,.025,3,4,0],
                bounds=([-.04,0,0,0,-4],[.04,.08,80,80,4]),
                max_nfev=3000)
print("tanh weight fit",r.x,"residual std",np.std(r.fun),"linear std",np.std(am-X@np.linalg.lstsq(X,am,rcond=None)[0]))
print("fc1 bias contrast regression",np.linalg.lstsq(X,b,rcond=None)[0])
print("fc1 bias residual std",np.std(b-X@np.linalg.lstsq(X,b,rcond=None)[0]))
