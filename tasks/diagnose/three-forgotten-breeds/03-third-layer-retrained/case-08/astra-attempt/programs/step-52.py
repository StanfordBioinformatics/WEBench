# WHY: Test an Adam-inspired algebraic rescaling of weight directions, without using EXECUTE data.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load("/work/weights_copy.npz"); G=np.load("/work/weight_diagnostics.npz")
rn=np.linalg.norm(W["conv3_w"].reshape(96,-1),axis=1)
K3=W["conv3_w"].sum((2,3));K4=G["K4"]
K5=W["conv5_w"].sum((2,3));K6=W["conv6_w"].sum((2,3))
b=W["conv3_b"]
records=[]
for head in ["signed","positive"]:
    H=G["C"] if head=="signed" else np.maximum(G["C"],0)
    for restrict in [0.,1.]:
        Q=H@W["fc1_w"]
        for K in [K6,K5]:
            Q=((1-restrict)*Q+restrict*np.maximum(Q,0))@K
        for rf in [.25,1.]:
            D=Q@(np.eye(96)+rf*K4)
            D-=D.mean(0)
            cn=np.sqrt(np.mean(D**2,axis=0))
            for power in [0.,1.]:
                T=(D/(cn[None]**power)).T
                T/=np.linalg.norm(T,axis=0,keepdims=True)
                # Joint weight-array fit: b3 + K3*v ~= T*c, with a nonnegative coefficient prior v.
                for cr in [.1,1.]:
                    reg=1.
                    X=np.block([[K3/rn[:,None],-T/rn[:,None]],
                                [np.sqrt(reg)*np.eye(64),np.zeros((64,16))],
                                [np.zeros((16,64)),np.sqrt(cr)*np.eye(16)]])
                    y=np.r_[-b/rn,np.full(64,np.sqrt(reg)*.3),np.zeros(16)]
                    fit=lsq_linear(X,y,bounds=(np.r_[np.zeros(64),np.full(16,-np.inf)],
                                               np.r_[np.full(64,1.5),np.full(16,np.inf)]))
                    c=fit.x[-16:]
                    records.append(c)
                    print(head,restrict,rf,power,cr,"lowest",np.argsort(c)[:5],
                          "coef",np.round(c,2))
R=np.array(records)
print("Average coefficient rank",np.round(np.argsort(np.argsort(R,axis=1),axis=1).mean(0),2))
np.save("/work/adam_direction_coefficients.npy",R)
