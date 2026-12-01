# WHY: Estimate relabelling-shift geometry from weight covariance, using intact within-group contrasts as references.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=W["fc2_w"]
groups=[[0,3,6,7],[11,1,2,4],[8,5,9,10]]
t=np.stack([B[g[0]] for g in groups])
l=np.stack([B[g[1:]].mean(0) for g in groups])
Ec=np.concatenate([B[g[1:]]-B[g[1:]].mean(0) for g in groups],axis=0)
Ac=A.copy();Ac[:,:128]-=Ac[:,:128].mean(1,keepdims=True)
for name,R in [("weights",np.eye(128)),("centered hidden coordinates",np.eye(128)-np.ones((128,128))/128),
               ("fc1 product",A),("fc1 product without row means",Ac)]:
    tr=t@R;lr=l@R;er=Ec@R
    tr-=tr.mean(0);lr-=lr.mean(0)
    c=np.linalg.norm(er)**2/6
    Vl=np.linalg.norm(lr)**2/2
    Vt=np.linalg.norm(tr)**2/2
    C=np.sum(tr*lr)/2
    M=Vl-c/12
    def fun(z):
        k,r=z
        return np.array([k*M-r*c/4-C,k*k*M+r*r*3*c/4-Vt])
    sol=least_squares(fun,[1,1],bounds=([0,0],[10,10]))
    print(name,"c,Vl,Vt,C,M",c,Vl,Vt,C,M,"k,r",sol.x,"residual",sol.fun)
    print("target Gram",tr@tr.T)
    print("lost-mean Gram",lr@lr.T)
    print("cross Gram",tr@lr.T)
# Adjacent-layer Gram comparison is a weight statistic, not an activation computation.
F=W["conv6_w"].reshape(128,-1)
G=F@F.T
H=A[:,:128].T@A[:,:128]
mask=~np.eye(128,dtype=bool)
print("conv6/fc1 Gram diagonal correlation",np.corrcoef(G.diagonal(),H.diagonal())[0,1])
print("conv6/fc1 Gram off-diagonal correlation",np.corrcoef(G[mask],H[mask])[0,1])
# Measure how much fc1 row-mean dispersion is associated with surviving-label readout weights.
q=t.mean(0)
X=np.column_stack([np.ones(128),q-q.mean(),B.mean(0)-B.mean()])
Y=np.column_stack([A[:,:128].mean(1),A[:,-1]])
coef=np.linalg.lstsq(X,Y,rcond=None)[0]
print("fc1 mean/bias regression coefficients [constant,recipient mean,all-class mean]:\n",coef)
print("residual std",np.std(Y-X@coef,axis=0))
