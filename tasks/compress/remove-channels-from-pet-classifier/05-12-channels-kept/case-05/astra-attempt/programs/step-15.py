# WHY: Construct a two-metric weight-tensor objective, normalized by BN6 and independent of image behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
D=np.load("/work/folded.npz")
F=D["K"].reshape(128,128,7)
A=D["A"]
gamma=np.asarray(W["bn6_gamma"],dtype=np.float64)
G5=np.load("/work/metrics.npz")["G5"]
M=.5*np.eye(128)+.5*G5/(np.trace(G5)/128)
L=np.zeros((8,128,8,128))
for p in range(8):
    for r in range(7):
        t=p+r-3
        if 0<=t<8:L[p,:,t,:]=F[:,:,r]
L=L.reshape(8,128,1024)
covs=[np.eye(8),.75**np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])]
allG=[]
Qo=A.T@A;Qo/=np.sqrt(np.diag(Qo)[:,None]*np.diag(Qo)[None,:])
mask=~np.eye(128,dtype=bool)
for name,Y in zip(["local","coherent"],covs):
    Cfield=np.kron(Y,M)
    G=np.array([[L[p]@Cfield@L[q].T for q in range(8)] for p in range(8)])
    avg=sum(G[p,p] for p in range(8))/8
    scale=gamma/np.sqrt(np.diag(avg))
    G=G*scale[None,None,:,None]*scale[None,None,None,:]
    allG.append(G)
    C=(sum(G[p,p] for p in range(8))/8)/gamma[:,None]/gamma[None,:]
    print(name,"incoming/outgoing angular alignment",np.corrcoef(C[mask],Qo[mask])[0,1])
allG=np.array(allG)
avg=np.mean(allG[:,np.arange(8),np.arange(8)],axis=(0,1))
ev,V=np.linalg.eigh(avg)
H=(V/np.sqrt(ev)[None,:]).T
X=V*np.sqrt(ev)[None,:]
U=X/gamma[:,None]
E=np.array([H@g@H.T for g in allG.reshape(-1,128,128)])
HE=np.einsum("ij,tjk->tik",U,E)
out=np.load("/work/deeper_metric.npz")
np.savez("/work/tensor_problem_robust.npz",E=E,HE=HE,U=U,
         Target=(out["sqrtout"]@A)*gamma[None,:],
         H=H,norm=gamma,outscale=np.ones(128),invout=out["invout"],
         const=0.,powers=np.arange(1,7),coeff=np.ones(6))
code=open("/work/trace_opt.py").read()
code=code.replace(
    'self.Ediag=self.E.reshape(8,8,128,128)[np.arange(8),np.arange(8)]',
    'self.Ediag=self.E.reshape(-1,8,8,128,128)[:,np.arange(8),np.arange(8)].reshape(-1,128,128)')
open("/work/trace_opt.py","w").write(code)
print("combined metric eigenvalue range",ev[0],ev[-1])
print("number of spatial-pair weight metrics",len(E))
