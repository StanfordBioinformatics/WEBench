# WHY: Fit statistical relationships between weight tensors to isolate the known fault directions; targets are parameter statistics, never network behavior.
import numpy as np
from scipy.optimize import least_squares
w=np.load('/work/weights.npz'); A=w['fc1_w']; b=w['fc1_b']; B=w['fc2_w']
y=A.mean(1); astd=A.std(1); bstd=B.std(0); bm=B.mean(0)
dog=[1,2,11]; cat=[4,8,10]; unaffected=[0,3,6,7]
D=np.column_stack([B[dog].mean(0)-B[5], B[cat].mean(0)-B[9]])
S=B[dog+cat].mean(0)-B[unaffected].mean(0)
print("D stats",D.mean(0),D.std(0), "corr",np.corrcoef(np.column_stack([y,D,S]).T))
models={}
for controlname,control in [
    ("intercept",np.ones((128,1))),
    ("stdA",np.column_stack([np.ones(128),astd])),
    ("stdB",np.column_stack([np.ones(128),bstd])),
    ("stdAB",np.column_stack([np.ones(128),astd,bstd])),
    ("stdAB_meanB",np.column_stack([np.ones(128),astd,bstd,bm])),
    ("stdAB_biasA",np.column_stack([np.ones(128),astd,bstd,b])),
]:
    for mode,F in [("Dsum",D.sum(1,keepdims=True)),("D",D),("DS",np.column_stack([D,S]))]:
        X=np.column_stack([control,F])
        co=np.linalg.lstsq(X,y,rcond=None)[0]; residual=y-X@co
        models[controlname+"_"+mode]=(co,float(np.std(residual)))
        print(controlname,mode,"coeff",co.round(5),"resstd",np.std(residual).round(6),"faultstd",np.std(F@co[-F.shape[1]:]).round(6))
print("Weight-only nonlinear saturation model")
# Tanh form represents sign-like coordinatewise Adam updates.
C=np.column_stack([np.ones(128), astd, bstd])
for scl in [0.03,0.06,0.1,0.2,1.0]:
    # Centering affects the intercept only.
    F=np.tanh((D-D.mean(0))/scl)
    X=np.column_stack([C,F])
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    print(scl,co.round(5),"resstd",np.std(y-X@co).round(6))
# Study whether the drift contrasts couple primarily to a shared input-channel direction.
X=np.column_stack([C,D])
co=np.linalg.lstsq(X,A,rcond=None)[0]
for k in range(2):
    v=co[-2+k]
    print("D channel coefficient",k,"mean,std,quantiles",v.mean(),v.std(),np.percentile(v,[0,10,25,50,75,90,100]))
print("conv6 bias / row-sum correlation",np.corrcoef(w['conv6_b'],w['conv6_w'].sum((1,2,3)))[0,1])
np.savez('/work/weight_stats.npz',D=D,S=S,C=C,y=y)
