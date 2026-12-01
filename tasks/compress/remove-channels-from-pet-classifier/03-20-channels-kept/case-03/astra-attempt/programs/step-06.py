# WHY: Diagnose algebraic reconstruction error and metric sensitivity, using weights only.
import numpy as np, sys
sys.path.insert(0,"/work")
from tensor_compress import coefficients, WeightTensorCompression
D=np.load("/work/objective.npz"); G=np.load("/work/geometry.npz")
W=np.load("/work/weights.npz"); Z=np.load("/work/best_decomposition.npz")
obj=WeightTensorCompression(D["R"],D["H"],D["M"],D["t"])
P=Z["Pmix"]; V=Z["V"]; B=Z["B"]; ts=Z["t"]
em,Um=np.linalg.eigh(D["M"])
L=(Um*np.sqrt(em)[None,:]).T
H=L@D["H"]; J=L@B
a,_=coefficients(D["t"]); c,_=coefficients(ts)
for n in range(1,9):
    T=np.outer(a[n-1],a[n-1])*D["R"]**n
    C=np.outer(a[n-1],c[n-1])*(obj.X@V.T)**n
    S=np.outer(c[n-1],c[n-1])*(V@V.T)**n
    target=np.sum((H.T@H)*T)
    error=target-2*np.sum((H.T@J)*C)+np.sum((J.T@J)*S)
    print("order",n,"target",target,"residual",error,"fraction",error/target)
for name in ["euclidean","conv5_rho0.0","conv5_rho0.5","conv5_rho0.8"]:
    R=G[name]
    std=np.sqrt(np.diag(P@R@P.T))
    print(name,"student scale quantiles",np.round(np.quantile(std,[0,.1,.5,.9,1]),5))
Ac=P@G["Q"]; bc=P@G["qb"]+ts
print("compressed conv norms",np.round(np.linalg.norm(Ac,axis=1),4))
print("compressed conv bias",np.round(bc,4))
print("mix negative mass/total",np.abs(P[P<0]).sum()/np.abs(P).sum())
oldlinear=D["H"]@(a[0,:,None]*G["Q"])
newlinear=B@(c[0,:,None]*Ac)
print("unweighted raw first-order path residual",
      np.linalg.norm(oldlinear-newlinear)**2/np.linalg.norm(oldlinear)**2)
