# WHY: Compare incoming and outgoing weight geometry under several analytic temporal metrics and linearized weight products.
import numpy as np,itertools
from scipy.linalg import block_diag
D=np.load("/work/source.npz")
A=D["W1"]; B=D["W2"]; C=D["W3"]; E=D["W4"]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
P=(E-E.mean(0))@C@B
u,s,vt=np.linalg.svd(P,full_matrices=False)
print("Class-product singular values",s)
print("Unit PC coordinates (first 5), incoming means and b1\n",np.c_[vt[:5].T*s[:5],A[:,:48].sum(1),A[:,48:].sum(1),D["b1"]])
tri=np.triu_indices(12,1)
Ts={}
for rho in [0,.5,.9,.98,1]:
    T=rho**np.abs(np.arange(48)[:,None]-np.arange(48)[None,:])
    Ts[rho]=block_diag(T,T)
for power in [1,1/2,1/3,1/4]:
    F=vt.T*s**power
    H=F@F.T
    H=H/np.sqrt(np.outer(np.diag(H),np.diag(H)))
    for rho,T in Ts.items():
        G=A@T@A.T
        G=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
        vals=[]
        for bad in itertools.combinations(range(12),3):
            good=np.setdiff1d(np.arange(12),bad)
            ix=np.triu_indices(9,1)
            g=G[np.ix_(good,good)][ix]; h=H[np.ix_(good,good)][ix]
            vals.append((float(np.corrcoef(g,h)[0,1]),bad))
        print("power",power,"rho",rho,"global",round(np.corrcoef(G[tri],H[tri])[0,1],3),"best",sorted(vals,reverse=True)[:4])
