# WHY: Compare nonnegative combinations of three weight-derived update directions; this fits parameter arrays, not network behavior.
import numpy as np
from scipy.special import softmax
from scipy.optimize import nnls, lsq_linear
W=np.load("/work/weights_copy.npz");G=np.load("/work/weight_diagnostics.npz")
H=np.load("/work/hypotheses.npy")
rn=np.linalg.norm(W["conv3_w"].reshape(96,-1),axis=1)
K3=W["conv3_w"].sum((2,3));M=K3/rn[:,None];b=W["conv3_b"]
D=G["F"]@W["conv6_w"].sum((2,3))@W["conv5_w"].sum((2,3))@(np.eye(96)+.5*G["K4"])
T=D/rn[None]
C=G["C"];C/=np.linalg.norm(C,axis=1,keepdims=True);S=C@C.T
v=lsq_linear(np.vstack([M,np.eye(64)]),np.r_[-b/rn,np.full(64,.3)],bounds=(0,1.5)).x
r=(b+K3@v)/rn
for temp in [2.,4.,6.]:
    for penalty in [0.,.1,1.]:
        losses=[];strengths=[]
        for mask in H:
            inds=np.flatnonzero(mask)
            z=temp*S.copy();z[:,inds]=-1000
            targets=softmax(z,axis=1)
            U=(targets[inds]@T-T[inds]).T
            scale=np.linalg.norm(U)/np.sqrt(3)
            U/=scale
            reg=np.sqrt(penalty)*(np.eye(3)-np.ones((3,3))/3)
            X=np.vstack([U,reg]);y=np.r_[r,np.zeros(3)]
            a,err=nnls(X,y)
            losses.append(err**2);strengths.append(a)
        losses=np.array(losses)
        print("temperature",temp,"unequal-strength penalty",penalty)
        for k in np.argsort(losses)[:5]:
            print(np.flatnonzero(H[k]).tolist(),"weight loss",round(float(losses[k]),4),
                  "relative strengths",np.round(strengths[k],3))
