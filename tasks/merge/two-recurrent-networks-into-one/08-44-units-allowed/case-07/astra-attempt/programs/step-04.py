# WHY: Derive constant-gate linear approximations and inspect their joint weight-space realization.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, eigvals
S=np.load("/work/sources.npz")
D={}
for p in ["A","B"]:
    wi=S[p+"_W_ih"].reshape(3,64,8); wh=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    sm=np.flatnonzero(np.linalg.norm(wi,axis=(0,2))<0.1)
    bg=np.setdiff1d(np.arange(64),sm)
    r=(1+np.tanh((bi[0,sm]+bh[0,sm])/2))/2
    z=(1+np.tanh((bi[1,sm]+bh[1,sm])/2))/2
    F=np.diag(z)+((1-z)*r)[:,None]*wh[2][np.ix_(sm,sm)]
    G=(1-z)[:,None]*wi[2,sm]
    d=(1-z)*(bi[2,sm]+r*bh[2,sm])
    C=np.r_[wh[:,bg,:].reshape(-1,64)[:,sm],S[p+"_V"][:,sm]]
    D.update({p+"_F":F,p+"_G":G,p+"_d":d,p+"_C":C,p+"_small":sm,p+"_big":bg})
    print("\n",p,"bias d norm/max",np.linalg.norm(d),np.max(abs(d)))
    print("F sv",np.round(np.linalg.svd(F,compute_uv=False),8))
    ev=eigvals(F)
    print("F eig",np.array(sorted(ev,key=lambda a: (a.real,a.imag))))
    gd=np.c_[G,d]
    R=solve_discrete_lyapunov(F,gd@gd.T)
    O=solve_discrete_lyapunov(F.T,C.T@C)
    print("reachability eigenvalues",np.linalg.eigvalsh((R+R.T)/2)[::-1])
    print("hankel sv",np.sqrt(np.maximum(0,np.sort(np.real(eigvals(R@O)))[::-1])))
F=block_diag(D["A_F"],D["B_F"])
G=np.r_[np.c_[D["A_G"],D["A_d"]],np.c_[D["B_G"],D["B_d"]]]
C=block_diag(D["A_C"],D["B_C"])
R=solve_discrete_lyapunov(F,G@G.T)
O=solve_discrete_lyapunov(F.T,C.T@C)
print("\nJOINT reachability eigenvalues",np.linalg.eigvalsh((R+R.T)/2)[::-1])
print("JOINT hankel sv",np.sqrt(np.maximum(0,np.sort(np.real(eigvals(R@O)))[::-1])))
D.update(F=F,G=G,C=C,R=R,O=O)
np.savez("/work/linear_structure.npz",**D)
