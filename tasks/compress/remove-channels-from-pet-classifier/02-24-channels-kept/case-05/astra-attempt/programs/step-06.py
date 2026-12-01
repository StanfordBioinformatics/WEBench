# WHY: Measure algebraic tensor errors with the layer's pooling geometry included.
import numpy as np, math
from scipy.special import ndtr, eval_hermitenorm
from scipy.linalg import eigh
S=np.load("/work/tensor_setup.npz")
st=np.load("/work/analysis_stats.npz")
K=S["K"].reshape(128,128,7); gamma=S["gamma"]; beta=S["beta"]
B=K*np.sqrt(st["v5"])[None,:,None]
occupancy=np.array([5,6,7,8,7,6,5])/8
nr=np.sqrt(np.sum(B*B*occupancy[None,None,:],axis=(1,2)))
Bc=B*gamma[:,None,None]/nr[:,None,None]
G=np.einsum("ict,jct,t->ij",Bc,Bc,occupancy)
lam,E=eigh(G/np.outer(gamma,gamma))
U=E*np.sqrt(np.maximum(lam,0))[None,:]
V=gamma[:,None]*U
P=np.linalg.solve(V,K.reshape(128,-1))
pb=np.linalg.solve(V,S["b"]-beta)
lift=[]
for r in range(8):
    a=np.zeros((128,128,8))
    for tap in range(7):
        pos=r+tap-3
        if 0<=pos<8:
            a[:,:,pos]=Bc[:,:,tap]
    lift.append(np.linalg.solve(V,a.reshape(128,-1)))
H=np.array([[lift[r]@lift[s].T for s in range(8)] for r in range(8)])
print("Average within-position metric error:",np.linalg.norm(np.mean([H[r,r] for r in range(8)],axis=0)-np.eye(128)))
print("Source average shifted-filter cosine:",
      [float(np.mean([np.trace((U@H[r,r+d])@U.T)/128 for r in range(8-d)]))
       for d in range(8)])
W=np.load("/work/source_weights.npz")
H2=W["fc2_w"].astype(float); H2-=H2.mean(axis=0,keepdims=True)
rw=np.sqrt(np.sum(H2*H2,axis=0)); rw/=np.sqrt(np.mean(rw*rw))
OM=S["O"]*rw[:,None]
def coef(t,N=8):
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    return np.column_stack([ndtr(t)]+[
        phi*eval_hermitenorm(n-2,-t)/np.sqrt(math.factorial(n)) for n in range(2,N+1)])
cs=coef(S["t"])
ener=np.zeros(8)
for r in range(8):
    for s in range(8):
        C=U@H[r,s]@U.T
        for n in range(1,9):
            ener[n-1]+=np.sum((OM.T@OM)*np.outer(cs[:,n-1],cs[:,n-1])*C**n)/64
print("Pooled tensor squared norms:",ener,"total",ener.sum())
for name in ["cluster_0","tensor_0"]:
    ans=np.load("/work/"+name+".npz")
    kp=ans["conv6_w"].reshape(24,-1)
    a=np.linalg.lstsq(K.reshape(128,-1).T,kp.T,rcond=None)[0].T
    q=a@V
    sig=np.linalg.norm(q,axis=1)
    q/=sig[:,None]
    t=(ans["conv6_b"]-a@(S["b"]-beta))/sig
    A=ans["fc1_w"]*sig[None,:]*rw[:,None]
    cc=coef(t)
    resid=ener.copy()
    for r in range(8):
        for s in range(8):
            Csc=U@H[r,s]@q.T
            Ccc=q@H[r,s]@q.T
            for n in range(1,9):
                resid[n-1]+=(np.sum((A.T@A)*np.outer(cc[:,n-1],cc[:,n-1])*Ccc**n)
                             -2*np.sum((OM.T@A)*np.outer(cs[:,n-1],cc[:,n-1])*Csc**n))/64
    print(name,"pooled tensor residuals:",resid,"relative",resid.sum()/ener.sum())
np.savez("/work/pooled_setup.npz",U=U,V=V,P=P,pb=pb,H=H,energy=ener,
         O=S["O"],t=S["t"],gamma=gamma,beta=beta,F=S["F"],d=S["d"],
         K=K.reshape(128,-1),b=S["b"])
