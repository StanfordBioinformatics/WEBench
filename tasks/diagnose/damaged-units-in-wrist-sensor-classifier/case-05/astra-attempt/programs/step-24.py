# WHY: Check positive-homogeneity norm-balance statistics and candidate extrapolation against intact-unit weight changes.
import numpy as np,pickle
S=np.load("/work/source.npz");I=np.load("/work/initial.npz")
g=np.array([0,2,4,5,6,7,8,10,11]);bad=np.array([1,3,9])
A=S["W1"];A0=I["W1"];B=S["W2"];B0=I["W2"]
din=np.sum(A*A,1)+S["b1"]**2-np.sum(A0*A0,1)-I["b1"]**2
dout=np.sum(B*B,0)-np.sum(B0*B0,0)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("healthy unit, norm change in/out, ratio\n",np.c_[g,din[g],dout[g],din[g]/dout[g]])
print("bad outgoing norm changes",dout[bad])
print("outgoing update norms",np.linalg.norm(B-B0,axis=0))
for intercept in [False,True]:
    X=np.c_[np.ones(12),dout] if intercept else dout[:,None]
    beta=np.linalg.lstsq(X[g],din[g],rcond=None)[0]
    p=X[bad]@beta
    prednorm=np.sqrt(np.maximum(0,p+np.sum(A0[bad]**2,1)+I["b1"][bad]**2))
    errs=[]
    for j in g:
        tr=g[g!=j];co=np.linalg.lstsq(X[tr],din[tr],rcond=None)[0]
        errs.append(X[j]@co-din[j])
    print("balance fit intercept",intercept,"coefficient",beta,"LOO RMSE",np.sqrt(np.mean(np.square(errs))),"pred incoming norm",prednorm)
with open("/work/gain_kernel_models.pkl","rb") as f:out,bs=pickle.load(f)
for band in ["HR1_3","ST1_2"]:
    print("\n",band)
    for mse,spec,pred,er in out[band][:3]:
        print(mse,spec,"LOO errors",np.round(er,3))
