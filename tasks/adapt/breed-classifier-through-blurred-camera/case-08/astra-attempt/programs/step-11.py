# WHY: Optimize convolution coefficients under explicit operator-norm and padding-sum constraints.
# The objective and all constraints are contractions of supplied weights and analytic metric matrices; no network is run.
import numpy as np
from scipy.linalg import null_space, eigh, solve
from scipy.optimize import minimize
d=np.load("/work/source_weights.npz")
m=np.load("/work/operator_metric.npz")
des=np.load("/work/constrained_design.npz")
S=np.load("/work/stage1_design.npz")["S"]
G,T,U=m["G"],m["T"],m["U"]
A,P=des["A"],des["P"]
L=np.linalg.cholesky(S)
K=d["conv1_w"].reshape(32,3,15)
Kc=np.einsum("ci,ocj->oij",L,K)
base=Kc@P.T
Q=null_space(A)
ev,Z=eigh(Q.T@G@Q)
F=Q@(Z/np.sqrt(ev)[None,:])
assert np.max(np.abs(F.T@G@F-np.eye(9)))<1e-7
B=m["B"];N=64
delta=np.arange(N)[:,None]-np.arange(N)[None,:]
ys=[0,1,2,16,29,30,31]
xs=[0,1,2,3,16,29,30,31]
positions=[(p,q) for p in ys for q in xs]
Gp=np.zeros((len(positions),15,15))
Up=Gp.copy()
def localgram(M,p,offsets):
    idx=2*p+np.array(offsets)
    valid=(idx>=0)&(idx<N);j=np.clip(idx,0,N-1)
    return M[j[:,None],j[None,:]]*valid[:,None]*valid[None,:]
for ell,wt in zip(m["scales"],m["weights"]):
    C=np.exp(-.5*(delta/ell)**2)
    for dest,M in [(Gp,B@C@B.T),(Up,C)]:
        for j,(p,q) in enumerate(positions):
            dest[j]+=wt*np.kron(localgram(M,p,[-1,0,1]),
                                localgram(M,q,[-2,-1,0,1,2]))
Np=np.einsum("ia,pij,jb->pab",F,Gp,F,optimize=True)
Vcolor=np.empty_like(Kc)
cap=1.4
stats=[]
for c in range(32):
    e0=np.einsum("mi,ij,mj->",Kc[c],U,Kc[c])
    eb=np.einsum("mi,ij,mj->",base[c],G,base[c])
    radius=np.sqrt(e0-eb)
    direction=Kc[c]@T.T@F
    z0=(direction/np.linalg.norm(direction)).ravel()
    epos0=np.einsum("mi,pij,mj->p",Kc[c],Up,Kc[c],optimize=True)
    apos=np.einsum("mi,pij,mj->p",base[c],Gp,base[c],optimize=True)
    bpos=np.einsum("mi,pij,ja->pma",base[c],Gp,F,optimize=True)
    def ineq(z):
        z=z.reshape(3,9)
        ep=apos+2*radius*np.einsum("pma,ma->p",bpos,z)
        ep+=radius**2*np.einsum("ma,pab,mb->p",z,Np,z,optimize=True)
        return cap**2-ep/epos0
    def ineq_jac(z):
        z=z.reshape(3,9)
        dz=2*radius*bpos+2*radius**2*np.einsum("pab,mb->pma",Np,z,optimize=True)
        return -dz.reshape(len(positions),27)/epos0[:,None]
    cons=[{"type":"eq","fun":lambda z:np.dot(z,z)-1,
           "jac":lambda z:2*z},
          {"type":"ineq","fun":ineq,"jac":ineq_jac}]
    res=minimize(lambda z:-np.dot(z0,z),z0,jac=lambda z:-z0,
                 constraints=cons,method="SLSQP",
                 options={"maxiter":600,"ftol":1e-11})
    feas=max(abs(np.dot(res.x,res.x)-1),max(0,-float(ineq(res.x).min())))
    if feas>2e-6:
        raise RuntimeError((c,res.message,feas))
    Vcolor[c]=base[c]+radius*res.x.reshape(3,9)@F.T
    stats.append((c,res.success,res.nit,float(np.dot(z0,res.x)),feas))
V=np.einsum("ci,oij->ocj",solve(L.T,np.eye(3)),Vcolor)
print("channel, convergence, iterations, retained projection alignment, constraint error")
for row in stats:print(row)
print("padding-sum maximum error:",np.max(np.abs(V@A.T-K@A.T)))
print("max coefficient magnitude:",np.max(np.abs(V)))
e0=np.einsum("omi,ij,omj->",Kc,U,Kc)
e1=np.einsum("omi,ij,omj->",Vcolor,G,Vcolor)
ec=np.einsum("omi,ij,omj->",Vcolor,T,Kc)
print("aggregate operator norm ratio:",np.sqrt(e1/e0))
print("aggregate operator relative error:",np.sqrt((e0+e1-2*ec)/e0))
out={k:d[k].astype(np.float64) for k in d.files if k!="cam_blur"}
out["conv1_w"]=V.reshape(32,3,3,5)
np.savez("/work/stage1_bounded.npz",**out)
np.savez("/work/boundary_operator_matrices.npz",G=Gp,U=Up,positions=positions)
