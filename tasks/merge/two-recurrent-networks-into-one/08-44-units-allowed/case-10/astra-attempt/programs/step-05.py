# WHY: Analyze joint reachability and shared modes using weight-derived Lyapunov
# equations and coordinate transformations only.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
D=np.load("/work/linear_analysis.npz")
S=np.load("/work/sources.npz")
F=block_diag(D["A_F"],D["B_F"])
U=np.vstack([np.column_stack([D[p+"_G"],D[p+"_d"]]) for p in ["A","B"]])
C=block_diag(D["A_C"],D["B_C"])
P=solve_discrete_lyapunov(F,U@U.T)
ep,T=np.linalg.eigh((P+P.T)/2)
idx=np.argsort(ep)[::-1]; ep=ep[idx]; T=T[:,idx]
np.set_printoptions(precision=9,suppress=True,linewidth=170)
print("Joint controllability eigenvalues:",ep)
q=np.count_nonzero(ep>ep[0]*1e-11)
T=T[:,:q]
f=T.T@F@T
u=T.T@U
c=C@T
print("reachable dimension",q)
print("invariance residual",np.linalg.norm(F@T-T@f))
print("input residual",np.linalg.norm(U-T@u))
print("reduced transition eig:",np.sort_complex(np.linalg.eigvals(f)))
print("reduced C norm",np.linalg.norm(c), "original C norm",np.linalg.norm(C))
p=solve_discrete_lyapunov(f,u@u.T)
o=solve_discrete_lyapunov(f.T,c.T@c)
ev,E=np.linalg.eigh((p+p.T)/2)
R=E*np.sqrt(np.maximum(ev,0))
evb,Eb=np.linalg.eigh(R.T@o@R)
order=np.argsort(evb)[::-1]
hsv=np.sqrt(np.maximum(evb[order],0)); Eb=Eb[:,order]
Tb=R@Eb@np.diag(1/np.sqrt(hsv))
Ti=np.linalg.inv(Tb)
print("joint Hankel singular values",hsv)
print("Balanced F:\n",Ti@f@Tb)
print("Balanced U:\n",Ti@u)
for pp in ["A","B"]:
    n=D[pp+"_N"]
    wi=S[pp+"_W_ih"].reshape(3,64,8)[:,n]
    print(pp,"nonlinear input norm per gate",np.linalg.norm(wi,axis=(1,2)))
np.savez("/work/joint_analysis.npz",F=F,U=U,C=C,P=P,T=T,f=f,u=u,c=c,Tb=Tb,Ti=Ti,hsv=hsv)
