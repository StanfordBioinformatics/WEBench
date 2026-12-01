# WHY: Regress weights on weight-derived low-rank and polynomial structure to estimate class-specific residual offsets.
import numpy as np
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]
Ac=A-A.mean(1,keepdims=True)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
for k in [4,6,7,8,10,12]:
    X=np.column_stack([np.ones(128),U[:,:k]])
    P=X@np.linalg.pinv(X)
    C=np.linalg.lstsq(X,B.T,rcond=None)[0]
    L=(X[:,1:]@C[1:]).T
    for terms in [[],[2],[2,3],[2,3,4]]:
        # One intercept and linear coefficient vector per class;
        # shared nonlinear coefficients across classes.
        D=np.zeros((12*128,12*(k+1)+len(terms)))
        y=B.ravel()
        for j in range(12):
            D[j*128:(j+1)*128,j*(k+1):(j+1)*(k+1)]=X
        for ti,t in enumerate(terms):
            D[:,-len(terms)+ti]=(L/.05).ravel()**t
        co=np.linalg.lstsq(D,y,rcond=None)[0]
        off=co[:12*(k+1)].reshape(12,k+1)[:,0]
        err=y-D@co
        print("rank",k,"terms",terms,"offset",np.round(off,4),
              "resid",round(np.sqrt(np.mean(err**2)),4),
              "nonlin",np.round(co[12*(k+1):],5))
