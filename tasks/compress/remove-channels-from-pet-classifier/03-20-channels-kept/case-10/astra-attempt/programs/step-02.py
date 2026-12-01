# WHY: Analyze signed weight alignment and first/second-order weight tensors, without running a network.
import numpy as np
from scipy.special import ndtr
d=np.load("/work/folded.npz")
K,b,F,f=[d[k] for k in ["K","b","F","f"]]
gamma=np.asarray(W["bn6_gamma"])
beta=np.asarray(W["bn6_beta"])
R=K/np.linalg.norm(K,axis=1)[:,None]
C=R@R.T
Fc=F/np.linalg.norm(F,axis=0)[None,:]
CF=Fc.T@Fc
iu=np.triu_indices(128,1)
print("correlation of conv6 and fc1 column cosines", np.corrcoef(C[iu],CF[iu])[0,1])
print("best opposite conv6 cosines", np.percentile((-C+np.eye(128)*-2).max(axis=1),[0,25,50,75,100]))
p=ndtr(beta/gamma)
phi=np.exp(-.5*(beta/gamma)**2)/np.sqrt(2*np.pi)
mu=gamma*phi+beta*p
print("BN6 mean-activation proxy range",mu.min(),mu.max(), "slope",p.min(),p.max())
G=F.T@F
q1=gamma*p
q2=gamma*phi/np.sqrt(2)
for name,H in [("fc1",G),("fc2*fc1",F.T@np.asarray(W["fc2_w"]).T@np.asarray(W["fc2_w"])@F)]:
    E1=np.sum(H*q1[:,None]*q1[None,:]*C)
    E2=np.sum(H*q2[:,None]*q2[None,:]*C**2)
    print(name,"first-order tensor norm squared",E1,"second-order",E2,"ratio",E2/E1)
print("fc1 bias norm",np.linalg.norm(f),"fc1 BN-derived mean proxy norm",np.linalg.norm(f+F@mu))
print("fc1 BN-derived mean proxy",np.round(f+F@mu,3))
print("FC column norm range",np.percentile(np.linalg.norm(F,axis=0),[0,25,50,75,100]))
for l in [5,6]:
    g=np.asarray(W[f"bn{l}_gamma"]);t=np.asarray(W[f"bn{l}_beta"])
    m=g*np.exp(-.5*(t/g)**2)/np.sqrt(2*np.pi)+t*ndtr(t/g)
    v=(g*g+t*t)*ndtr(t/g)+g*t*np.exp(-.5*(t/g)**2)/np.sqrt(2*np.pi)-m*m
    print("layer",l,"BN-derived relu moments",np.percentile(m,[0,25,50,75,100]),np.percentile(v,[0,25,50,75,100]))
print("conv6 DC/summed-position spectrum")
J=K.reshape(128,128,7).sum(axis=2)
sv=np.linalg.svd(F@J,compute_uv=False)
print(np.round(sv[:30],3))
print("energy",[(k,float(np.sum(sv[:k]**2)/np.sum(sv**2))) for k in [8,10,12,15,20]])
np.savez("/work/moments.npz",p=p,phi=phi,mu=mu,gamma=gamma,beta=beta)
