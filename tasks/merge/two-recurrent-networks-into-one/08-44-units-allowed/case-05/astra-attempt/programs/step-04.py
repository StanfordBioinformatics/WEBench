# WHY: Form a common reachable realization and analytic input-covariance Gramians for weight-only reduction.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
S=np.load("/work/sources.npz")
J=np.load("/work/linear_joint.npz")
ge,U=np.linalg.eigh((J["G"]+J["G"].T)/2)
U=U[:,-15:][:,::-1]
M=U.T@J["M"]@U
B=U.T@J["C"][:,:8]; b=U.T@J["C"][:,8]
D=J["D"]@U
print("reachable invariance residual",np.linalg.norm(J["M"]@U-U@M))
print("input residual",np.linalg.norm(J["C"]-U@(U.T@J["C"])))
print("spectral radius",max(abs(np.linalg.eigvals(M))))
# Stationary autocovariances from the public input law, not generated examples.
R=np.zeros((48,8,8))
var_control=np.mean((np.arange(-64,65)/64)**2)
var_white=np.mean(np.arange(16,65)*(np.arange(16,65)+1)/(3*64**2))
var_pulse=np.mean((np.arange(32,65)/64)**2)
lengths=np.arange(8,49)
for k in range(48):
    R[k,:3,:3]=np.eye(3)*var_control*np.mean(np.maximum(lengths-k,0))/np.mean(lengths)
R[0,3:6,3:6]=np.eye(3)*var_white
for k in range(3):
    v=var_pulse*np.mean(np.maximum(np.arange(1,4)-k,0))/25
    R[k,6:,6:]=v*np.array([[1,.25],[.25,.75]])
Q=B@R[0]@B.T
Mk=np.eye(15)
for k in range(1,48):
    Mk=Mk@M
    term=Mk@B@R[k]@B.T
    Q+=term+term.T
P=solve_discrete_lyapunov(M,Q)
P=(P+P.T)/2
mu=np.linalg.solve(np.eye(15)-M,b)
# The bias direction is retained as a weight-derived DC direction.
Pmean=P+np.outer(mu,mu)
print("input covariance diagonal",np.diag(R[0]))
print("stationary covariance eigenvalues",np.linalg.eigvalsh(P)[::-1])
print("bias-direction norm",np.linalg.norm(mu))
weights=[]; off=0
for p in ["A","B"]:
    pp=np.load("/work/"+p+"_partition.npz")
    core=pp["core"]; nc=len(core)
    vc=S[p+"_V"][:,core]
    wh=S[p+"_W_hh"].reshape(3,64,64)
    print("\n",p,"core index, output norm, recurrent fanout norm")
    for j,u in enumerate(core):
        print(u,np.linalg.norm(vc[:,j]),np.linalg.norm(wh[:,core,u]))
    print(p,"linear readout weight norms in reachable coordinates",
          np.linalg.norm(D[off+3*nc:off+3*nc+4],axis=1))
    off+=3*nc+4
for name, factors in [("raw",(1,1,1,1)),("gate_scaled",(.25,.5,1,2)),("readout_priority",(.25,.5,1,4))]:
    w=[]
    for p in ["A","B"]:
        nc=len(np.load("/work/"+p+"_partition.npz")["core"])
        w.extend(np.repeat(factors[:3],nc));w.extend([factors[3]]*4)
    w=np.array(w)
    O=solve_discrete_lyapunov(M.T,(w[:,None]*D).T@(w[:,None]*D))
    pe,pu=np.linalg.eigh(Pmean)
    sq=pu*np.sqrt(np.maximum(pe,0))[None,:]
    hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(sq.T@O@sq),0))[::-1]
    print(name,"covariance/observability singular values",hsv)
np.savez("/work/common_linear.npz",U=U,M=M,B=B,b=b,D=D,R=R,P=P,Pmean=Pmean,mu=mu)
