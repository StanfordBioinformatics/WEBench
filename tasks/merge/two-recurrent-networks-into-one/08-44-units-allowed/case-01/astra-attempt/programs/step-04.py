# WHY: Identify shared reachable directions and quantify linear model-reduction errors using only weight products and Lyapunov equations.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, svd, eigvals
D=np.load("/work/linear_parts.npz")
F=block_diag(D["A_F"],D["B_F"])
G=np.vstack([D["A_G"],D["B_G"]]); d=np.r_[D["A_d"],D["B_d"]]
C=block_diag(D["A_C"],D["B_C"])
X=np.column_stack([G,d]); blocks=[]
for k in range(256):
    blocks.append(X); X=F@X
K=np.concatenate(blocks,axis=1)
U,s,_=svd(K,full_matrices=False)
print("Joint controllability singular values:\n",s)
U=U[:,:16]; f=U.T@F@U; g=U.T@G; b=U.T@d; c=C@U
print("invariance residual",np.linalg.norm(F@U-U@f))
print("input residual",np.linalg.norm(G-U@g),"bias residual",np.linalg.norm(d-U@b))
print("projected observation singular values",np.linalg.svd(c,compute_uv=False))
print("reduced eigenvalues",np.sort_complex(eigvals(f)))
np.set_printoptions(precision=7,suppress=True,linewidth=160)
for p,offset in [("A",0),("B",52)]:
    print(p,"observation block norms", [np.linalg.norm(c[offset+i*16:offset+(i+1)*16]) for i in range(3)],
          "output",np.linalg.norm(c[offset+48:offset+52]))
# Controllability weighting: raw equal input channels and bias; observation weights can reflect global activation Lipschitz constants.
for obsweights in [(1,1,1,1),(.25,.5,1,1),(.25,.5,1,4),(0,0,0,1)]:
    w=np.tile(np.r_[np.full(16,obsweights[0]),np.full(16,obsweights[1]),np.full(16,obsweights[2]),np.full(4,obsweights[3])],2)
    cw=w[:,None]*c
    P=solve_discrete_lyapunov(f,np.column_stack([g,b])@np.column_stack([g,b]).T)
    Q=solve_discrete_lyapunov(f.T,cw.T@cw)
    ep,up=np.linalg.eigh(P); eq,uq=np.linalg.eigh(Q)
    Lp=up*np.sqrt(np.maximum(ep,0)); Lq=uq*np.sqrt(np.maximum(eq,0))
    print("observation weights",obsweights,"Hankel singular values",svd(Lq.T@Lp,compute_uv=False))
np.savez("/work/shared16.npz",U=U,F=f,G=g,d=b,C=c)
