# WHY: Optimize a convolutional factorization using only composed source/target
# weight kernels. Fixed affine-response constraints are maintained throughout.
import numpy as np
from scipy.linalg import solve
from time import monotonic
Q=np.load("/work/linear_split_initial.npz")
C0=Q["C"];D0=Q["D"];U=Q["U"];L=Q["L"];R=Q["reference"]
Nc=Q["Nc"];Nd=Q["Nd"];scale=Q["scale"];SLN=Q["shifted_LN"]
C=C0.copy();D=D0.copy()

def shifts(K):
    out=np.zeros((4,3*14*14,K.shape[-1]))
    for s,(dy,dx) in enumerate([(0,0),(0,4),(4,0),(4,4)]):
        z=np.zeros((3,14,14,K.shape[-1]))
        z[:,dy:dy+10,dx:dx+10,:]=K.reshape(3,10,10,-1)
        out[s]=z.reshape(3*14*14,-1)
    return out
def composed(C,D):
    return np.einsum("ojs,srj->or",D,shifts(L@C.T),optimize=True)
def error(C,D):
    return np.linalg.norm((composed(C,D)-R)*scale[:,None])/np.linalg.norm(R*scale[:,None])

SQ0=shifts(L@C0.T)
start=monotonic()
best=(error(C,D),C.copy(),D.copy())
print("initial kernel error",best[0])
for it in range(30):
    SQ=shifts(L@C.T)
    X=SQ.transpose(1,2,0).reshape(R.shape[1],16)
    Z=X@Nd
    gram=Z.T@Z
    lam=1e-6*np.trace(gram)/gram.shape[0]
    rhs=(R-X@D0.reshape(12,16).T).T if False else R.T-X@D0.reshape(12,16).T
    theta=solve(gram+lam*np.eye(gram.shape[0]),Z.T@rhs,assume_a="pos")
    D=(D0.reshape(12,16)+(Nd@theta).T).reshape(12,4,4)

    design=np.einsum("ojs,srk->orjk",D,SLN,optimize=True).reshape(12*R.shape[1],-1)
    base=np.einsum("ojs,srj->or",D,SQ0,optimize=True)
    rowweight=np.repeat(scale,R.shape[1])
    weighted=design*rowweight[:,None]
    rhs=((R-base)*scale[:,None]).reshape(-1)
    gram=weighted.T@weighted
    lam=1e-6*np.trace(gram)/gram.shape[0]
    theta=solve(gram+lam*np.eye(gram.shape[0]),weighted.T@rhs,assume_a="pos")
    C=C0+theta.reshape(4,-1)@Nc.T
    err=error(C,D)
    if err<best[0]:best=(err,C.copy(),D.copy())
    if it%5==4:
        print("iteration",it+1,"kernel error",err,
              "C norm",np.linalg.norm(C),"D norm",np.linalg.norm(D))
C,D=best[1],best[2]
stats=np.repeat(Q["affine_directions"],9,axis=0)
print("final kernel error",best[0])
print("C affine-constraint error",np.max(abs(C@stats-Q["fixed_stats"])))
print("D sum-constraint error",np.max(abs(D.sum(2)-U)))
print("full DC/bias-response error",
      np.max(abs(D.sum(2)@(C@stats)-Q["response"])))
print("elapsed seconds",monotonic()-start)
np.savez("/work/linear_split_optimized.npz",C=C.reshape(4,8,3,3),
         D=D.reshape(12,4,2,2),U=U,kernel_error=best[0],
         C_stats=C@stats,response=Q["response"])
