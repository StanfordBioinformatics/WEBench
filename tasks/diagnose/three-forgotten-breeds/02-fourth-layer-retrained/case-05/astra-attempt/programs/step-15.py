# WHY: Deconfound correlated class weight directions using weight-only Gram inverses.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz"); ds=np.load("/work/directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=190)
B=s["B"]; b=w["conv4_b"]
n=np.linalg.norm(w["conv4_w"].reshape(96,-1),axis=1)
X=np.column_stack([np.ones(96),B.sum(1),n])
Q=np.linalg.qr(X)[0]; r=b-Q@(Q.T@b)
for name in ds.files:
    D=ds[name]; D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",name)
    for ridge in [.01,.1,.3,1,3]:
        A=D.T-Q@(Q.T@D.T)
        a=np.linalg.solve(A.T@A+ridge*np.eye(16),A.T@r)
        print("projected ridge",ridge,"coeff",a,"lowest",np.argsort(a)[:5])
    for mu in [.4,.5,.6]:
        rmu=b+mu*B.sum(1)
        nuisance=np.column_stack([np.ones(96),n])
        q=np.linalg.qr(nuisance)[0]
        a=D.T-q@(q.T@D.T); rmu-=q@(q.T@rmu)
        coef=np.linalg.solve(a.T@a+.3*np.eye(16),a.T@rmu)
        print("mean",mu,"coef",coef,"lowest",np.argsort(coef)[:5])
D=ds["signed"]; D/=np.linalg.norm(D,axis=1,keepdims=True)
print("\nSigned class correlations")
print(D@D.T)
