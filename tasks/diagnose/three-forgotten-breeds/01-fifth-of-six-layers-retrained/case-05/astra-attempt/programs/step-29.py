# WHY: Decompose weight-only bias residuals in the class-direction basis, accounting for correlations.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz");w={k:z[k] for k in z.files}
A=w["conv6_w"].sum((2,3));B=w["conv5_w"].sum((2,3))
F=w["fc2_w"];H=w["fc1_w"]
C=np.zeros((96,96));cs=w["conv4_w"].sum((2,3))
for g in range(4):C[g*24:(g+1)*24,g*24:(g+1)*24]=cs[g*24:(g+1)*24]
X=np.column_stack([C,-np.ones(96)])
rp=np.r_[np.ones(96),.01];pr=np.r_[np.full(96,.4),-.1]
sol=lsq_linear(np.vstack([X,np.diag(np.sqrt(rp))]),
 np.r_[-w["conv4_b"],np.sqrt(rp)*pr],
 bounds=(np.r_[np.full(96,.05),-1.],np.r_[np.full(96,2.),1.])).x
for mode in ["linear","positive6","positive56","posout"]:
    d6=(F-F.mean(0))@H if mode!="posout" else np.maximum(F,0)@H
    if mode in ["positive6","positive56"]:d6=np.maximum(d6,0)
    D=d6@A
    if mode=="positive56":D=np.maximum(D,0)
    D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",mode)
    if mode=="linear":
        print("Correlation with units 5,8,12,13:")
        print(np.round((D@D.T)[:,[5,8,12,13]],2))
    # Intercept handles a class-independent BN shift.
    Q=np.column_stack([D.T,np.ones(128)])
    for offset in [0,.1,.2]:
        r=w["conv5_b"]+B@(sol[:96]+offset)
        for ridge in [.01,.1,1.]:
            reg=np.r_[np.full(16,ridge),.0001]
            coef=np.linalg.solve(Q.T@Q+np.diag(reg),Q.T@r)[:16]
            coef-=coef.mean()
            print("offset/ridge",offset,ridge,"coef",np.round(coef,2),"low",np.argsort(coef)[:5])
