# WHY: Separate weight-only diagnostic assumptions, especially equal-channel scales suggested by training batch normalization.
import numpy as np
from scipy.stats import rankdata
W=np.load("/work/weights.npz")
C=W["conv2_w"]; S={i:W[f"conv{i}_w"].sum(axis=(2,3)) for i in [2,3,4,5,6]}
R0=np.zeros((96,96))
for g in range(4): R0[g*24:(g+1)*24,g*24:(g+1)*24]=S[4][g*24:(g+1)*24]
H=W["fc2_w"]-W["fc2_w"].mean(axis=0)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
allr=[]
for residual in [.25,.5,1,2,4]:
    for leak in [0,.25,.5,1]:
        d=H.copy()
        for a in [W["fc1_w"],S[6],S[5],np.eye(96)+residual*R0,S[3]]:
            d=(np.maximum(d,0)+leak*np.minimum(d,0))@a
            d-=d.mean(axis=0)
            d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
        d=np.maximum(d,0)
        d/=d.sum(axis=1,keepdims=True)+1e-12
        for biasfactor in [0,.5,1,2,4]:
            for denom in [np.linalg.norm(S[2],axis=1),np.linalg.norm(C.reshape(64,-1),axis=1)]:
                v=-(S[2].sum(axis=1)+biasfactor*W["conv2_b"])/denom
                score=d@((v-v.mean())/v.std())
                allr.append(rankdata(-score))
                if residual==1 and leak==0:
                    print("Residual=1 leak=0 biasfactor",biasfactor,
                          "denom", "DC" if np.allclose(denom,np.linalg.norm(S[2],axis=1)) else "full",
                          "scores",score, "top",np.argsort(-score)[:6])
allr=np.array(allr)
print("Equal-channel ensemble mean rank",allr.mean(axis=0))
print("Equal-channel ensemble top-three fraction",(allr<=3).mean(axis=0))

# Fixed conv3 folded-bias compatibility provides a separate scale check.
A=S[3]; b=W["conv3_b"]
m=-np.dot(A.sum(axis=1),b)/np.dot(A.sum(axis=1),A.sum(axis=1))
print("Conv3 common incoming scale from folded-bias least squares:",m)
print("Conv1 per-channel filter norms:",np.linalg.norm(W["conv1_w"].reshape(32,-1),axis=1))
