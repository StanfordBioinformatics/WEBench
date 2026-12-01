# WHY: Jointly decompose conv5 weights/biases into channel coefficients, a common offset,
# and fixed downstream class directions; no behavior or activations are used.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights_copy.npz")
dirs=np.load("/work/class_directions.npz")
A=w["conv5_w"].sum((2,3)); b=w["conv5_b"]
P=np.eye(96)-np.ones((96,96))/96
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for key in ["signed/signed/signed","signed/positive/positive","positive/positive/positive"]:
    D=dirs[key]
    print("\nDIRECTIONS",key)
    for rm in [.25,1,4,16]:
        for rc in [.03,.15]:
            # b + A*mu = beta + D.T*c; regularize channel deviations
            # and class coefficients, leaving the common channel level free.
            M=np.vstack([np.c_[A,-np.ones(128),-D.T],
                         np.c_[np.sqrt(rm)*P,np.zeros((96,17))],
                         np.c_[np.zeros((16,97)),np.sqrt(rc)*np.eye(16)]])
            y=np.r_[-b,np.zeros(112)]
            lo=np.r_[np.zeros(96),-1,np.full(16,-np.inf)]
            hi=np.r_[np.full(96,3),1,np.full(16,np.inf)]
            x=lsq_linear(M,y,bounds=(lo,hi),tol=1e-10).x
            c=x[97:]; r=b+A@x[:96]-x[96]-D.T@c
            print("rm,rc",rm,rc,"mu mean/std",np.round([x[:96].mean(),x[:96].std()],3),
                  "beta",round(x[96],3),"resstd",round(r.std(),3),
                  "lowest",np.argsort(c)[:4],"\nc",np.round(c,3))
