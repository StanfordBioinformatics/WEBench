# WHY: Estimate the two known fault-direction coefficients and common offset from unchanged-trunk weight geometry, with no behavioral objective.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz");E=np.load("/work/proposed_design.npz")
A=D["fc1_w"];B=D["fc2_w"];V=E["V"];d=E["d"];G=E["G"];n=128
P=np.eye(n)-np.ones((n,n))/n
Q=V@B
Qcenter=Q-Q.mean(1,keepdims=True)
Dq=V@d
T=D["conv6_w"].reshape(n,-1)
mask=~np.eye(n,dtype=bool)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
results=[]
for name,t in [("raw",T),("normed",T/np.linalg.norm(T,axis=1,keepdims=True)),
               ("spatial",D["conv6_w"].sum((2,3)))]:
    K=t@t.T;X=np.column_stack([np.ones(mask.sum()),K[mask]]);Pi=np.linalg.pinv(X)
    def loss(theta,free=True):
        ac,ad,beta=theta[:3]
        if free: gamma=theta[3]
        else: gamma=np.array([ac,ad])@(Q.mean(1)-.75*Dq)
        u=np.array([ac,ad])@Qcenter+gamma
        Z=A-np.outer(u,np.ones(n))-beta*G@A@P
        z=(Z.T@Z)[mask]
        return np.mean((z-X@(Pi@z))**2)
    fixed=minimize(lambda x:loss(x,False),[.14,.14,.05],method="L-BFGS-B",
                   bounds=[(0,.3),(0,.3),(-.2,.5)],
                   options={"ftol":1e-15,"gtol":1e-10})
    free=minimize(loss,[.14,.14,.05,.003],method="L-BFGS-B",
                  bounds=[(0,.3),(0,.3),(-.2,.5),(-.01,.015)],
                  options={"ftol":1e-15,"gtol":1e-10})
    print(name,"trajectory-constrained",fixed.x,fixed.fun,
          "gamma",fixed.x[:2]@(Q.mean(1)-.75*Dq))
    print(name,"free-offset",free.x,free.fun)
    results.append((fixed.x,free.x))
print("equal conservative coefficients",.19/np.sqrt(2))
np.savez("/work/coefficient_diagnostics.npz",fixed=np.array([r[0] for r in results]),free=np.array([r[1] for r in results]))
