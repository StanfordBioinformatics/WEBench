# WHY: Compare weight-only incoming-shift models motivated by Adam; no examples, activations, or network outputs are used.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=5,suppress=True,linewidth=170)
L=np.zeros((2,12)); L[0,[0,3,5,8]]=-1; L[0,3]=3
L[1,[4,9,10,11]]=-1; L[1,10]=3
Cc=C-C.mean(1,keepdims=True)
D=L@Cc
r=A.mean(1)
Ar=A-r[:,None]
ctrl=np.column_stack([np.ones(128),np.linalg.norm(Ar,axis=1),Cc.mean(0),Cc.std(0)])
# Standardize all nonconstant controls for conditioning.
ctrl[:,1:]=(ctrl[:,1:]-ctrl[:,1:].mean(0))/ctrl[:,1:].std(0)
models={}
models["linear_two"]=D.T
models["linear_sum"]=D.sum(0)[:,None]
for scale in [.1,.2,.3,.5,1.0]:
    models["tanh_two_"+str(scale)]=np.tanh(D.T/scale)
    models["tanh_sum_"+str(scale)]=np.tanh(D.sum(0)[:,None]/scale)
models["relative_two"]=D.T/(.1+Cc.std(0)[:,None])
models["relative_sum"]=D.sum(0)[:,None]/(.1+Cc.std(0)[:,None])
rng=np.random.default_rng(4)
folds=np.array_split(rng.permutation(128),8)
base=np.linalg.lstsq(ctrl,r,rcond=None)[0]
print("Control-only residual SD:",np.std(r-ctrl@base))
results=[]
for name,F in models.items():
    F=F-F.mean(0)
    X=np.column_stack([ctrl,F])
    co=np.linalg.lstsq(X,r,rcond=None)[0]
    prediction=np.zeros(128)
    for test in folds:
        train=np.setdiff1d(np.arange(128),test)
        c=np.linalg.lstsq(X[train],r[train],rcond=None)[0]
        prediction[test]=X[test]@c
    delta=F@co[ctrl.shape[1]:]
    results.append((np.mean((r-prediction)**2),name,np.std(r-X@co),np.std(delta),co[ctrl.shape[1]:]))
for item in sorted(results):
    print("CV MSE,name,residualSD,shiftSD,coefficients:",item)
# Incoming-bias projection on the same contrast is an independent tensor diagnostic.
print("Bias regression contrast coeff:",np.linalg.lstsq(np.column_stack([ctrl,D.T]),b,rcond=None)[0][-2:])
print("A rowmean vs rowcenter norm correlation",np.corrcoef(r,np.linalg.norm(Ar,axis=1))[0,1])
