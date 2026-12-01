# WHY: Derive the bias-aware suppression direction and decompose the cross-layer repair into weight-only components.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/weights.npz")
A=np.column_stack((z["fc1_w"],z["fc1_b"]))
B=np.column_stack((z["fc2_w"],z["fc2_b"]))
groups=[[0,1,5,6],[2,3,9,11],[4,7,8,10]]
targets=[1,9,10]
missing=[i for i in range(12) if i not in targets]
q_w=B[:,:128].mean(0); q_w/=np.linalg.norm(q_w)
difference=B[missing].mean(0)-B[targets].mean(0)
q_b=difference[-1]/(difference[:128]@q_w)
q=np.r_[q_w,q_b]; q/=np.linalg.norm(q)
C0=B-np.outer(B@q,q)
C0-=C0.mean(0)
C=C0.copy()
models=[]
for g,t in zip(groups,targets):
    a=[i for i in g if i!=t]
    m=C0[a].mean(0)
    s2=9/8*np.mean(np.sum((C0[a]-m)**2,axis=1))
    G2=m@m-s2/9
    cross=C0[t]@m
    n2=C0[t]@C0[t]
    def res(p):
        gamma,rho=p
        return [gamma*G2-rho*s2/3-cross,gamma**2*G2+rho**2*s2-n2]
    gamma,rho=least_squares(res,[1.5,.8],bounds=([0,0],[10,10])).x
    aa=4/(gamma+3*rho); bb=1-aa*gamma
    C[t]=aa*C0[t]+bb*m
    models.append([gamma,rho,aa,bb])
C-=C.mean(0)
S=B[:,:128]-B[:,:128].mean(0)
F=np.linalg.pinv(S.T)@A
delta0=(C0[:,:128]-S).T@F
deltaG=(C[:,:128]-C0[:,:128]).T@F
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("suppression bias coordinate",q[-1])
print("models [group amplification, retained contrast, target coefficient, missing-mean coefficient]\n",np.array(models))
print("repaired biases",C[:,-1])
print("pre group-repair bias subset means",C0[missing,-1].mean(),C0[targets,-1].mean())
print("source class-code explained A norm",np.linalg.norm(S.T@F),"total",np.linalg.norm(A))
u,s,v=np.linalg.svd(A,full_matrices=False)
for name,d in [("suppression",delta0),("group",deltaG),("total",delta0+deltaG)]:
    print(name,"norm",np.linalg.norm(d),"mean",d[:,:128].mean(),"biasnorm",np.linalg.norm(d[:,-1]),
          "spectrum",np.linalg.svd(d,compute_uv=False)[:6])
    print("PC diagonal",np.diag(u.T@d@v.T)[:8])
    print("rowmean extrema",d[:,:128].mean(1).min(),d[:,:128].mean(1).max())
print("suppression/group cosine",np.sum(delta0*deltaG)/np.linalg.norm(delta0)/np.linalg.norm(deltaG))
np.savez("/work/design.npz",C=C,C0=C0,q=q,models=np.array(models),delta0=delta0,deltaG=deltaG)
