# WHY: Construct a weight-only affine fallback and measure projections of quadratic weight tensors.
import numpy as np
from scipy.special import ndtr
z=np.load("/work/folded.npz")
a=np.load("/work/weight_analysis.npz")
C,b,F,f,H,gamma,beta=[z[k] for k in ["C","b","F","f","H","gamma","beta"]]
G,P=a["G"],a["P"]
t=beta/gamma
phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
d=ndtr(t)
mu=gamma*phi+beta*d
L=F*d[None,:]@C
Lp=(L.reshape(128,128,7)@P).reshape(128,-1)
U,S,Vt=np.linalg.svd(G@Lp,full_matrices=False)
Ur=U[:,:16]
R=Ur.T@G@(F*d[None,:])
Br=R@C
sc=np.linalg.norm(Br,axis=1)
B=Br/sc[:,None]
A=np.linalg.solve(G,Ur)*sc[None,:]
R=R/sc[:,None]
offset=np.full(16,40.0)
cb=R@(b-beta)+offset
fb=f+F@mu-A@offset
np.savez("/work/linear_fallback.npz",
         conv6_w=B.reshape(16,128,7,1).astype(np.float64),
         conv6_b=cb.astype(np.float64),fc1_w=A.astype(np.float64),fc1_b=fb.astype(np.float64))
print("Fallback pooled weighted residual fraction",np.sum(S[16:]**2)/np.sum(S**2))
print("Fallback weight magnitudes",*[np.max(np.abs(v)) for v in [B,cb,A,fb]])
# Norms of second-order weight tensors and their input-subspace projections.
tau=np.sqrt(np.sum(gamma**2)/np.sum(C*C))
D=tau*C
q=phi/(2*gamma)
O=G@(F*q[None,:])
OG=O.T@O
Qnorm2=np.sum(OG*(D@D.T)**2)
uu,ss,vv=np.linalg.svd(G@(F*d[None,:])@D,full_matrices=False)
print("isotropic scale inferred from BN weights",tau)
for r in [4,8,10,12,16,24,32,64]:
    cp=D@vv[:r].T
    qproj=np.sum(OG*(cp@cp.T)**2)
    diag=O@(cp*cp)
    diagenergy=np.sum(diag*diag)
    print("r",r,"linear product energy",np.sum(ss[:r]**2)/np.sum(ss**2),
          "quadratic input projection fraction",qproj/Qnorm2,
          "axis-diagonal fraction",diagenergy/Qnorm2)
np.savez("/work/tensor_analysis.npz",tau=tau,d=d,mu=mu,q=q,U=uu,S=ss,V=vv,Qnorm2=Qnorm2)
