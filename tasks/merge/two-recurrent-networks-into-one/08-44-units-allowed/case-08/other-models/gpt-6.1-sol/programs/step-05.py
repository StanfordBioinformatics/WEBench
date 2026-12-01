# WHY: Compute weight-only linear-system Gramians and shared reachable subspaces to design a reduced realization.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, eigh
D=np.load('/work/sources.npz'); K=np.load('/work/blocks.npz')
As=[]; Bs=[]; Cs=[]
for p in ['A','B']:
    core=K[p+'_core']; lin=K[p+'_lin']
    a=K[p+'_a']; b=np.column_stack([K[p+'_b'], K[p+'_d']])
    wh=D[p+'_W_hh'].reshape(3,64,64)
    c=np.concatenate([wh[:,core][:,:,lin].reshape(-1,len(lin)),D[p+'_V'][:,lin]])
    As.append(a); Bs.append(b); Cs.append(c)
    P=solve_discrete_lyapunov(a,b@b.T)
    ev=eigh((P+P.T)/2,eigvals_only=True)[::-1]
    print(p,"reachability eigenvalues",ev)
    Q=solve_discrete_lyapunov(a.T,c.T@c)
    pe,pu=eigh((P+P.T)/2); idx=pe>max(pe)*1e-13
    R=pu[:,idx]*np.sqrt(pe[idx])
    hsv=np.sqrt(np.maximum(eigh(R.T@Q@R,eigvals_only=True),0))[::-1]
    print(p,"Hankel singular values",hsv)
a=block_diag(*As); b=np.concatenate(Bs); c=block_diag(*Cs)
P=solve_discrete_lyapunov(a,b@b.T)
Q=solve_discrete_lyapunov(a.T,c.T@c)
ev,u=eigh((P+P.T)/2)
print("\nJOINT reachability eigenvalues",ev[::-1])
idx=ev>max(ev)*1e-13
R=u[:,idx]*np.sqrt(ev[idx])
hsv=np.sqrt(np.maximum(eigh(R.T@Q@R,eigvals_only=True),0))[::-1]
print("JOINT Hankel singular values",hsv)
print("A/B linear eigenvalue nearest matches")
ea=np.linalg.eigvals(As[0]); eb=np.linalg.eigvals(As[1])
for e in ea[np.argsort(-np.abs(ea))][:20]:
    print(e,"nearest B diff",np.min(np.abs(e-eb)))
np.savez('/work/linear_system.npz',a=a,b=b,c=c,P=P,Q=Q)
