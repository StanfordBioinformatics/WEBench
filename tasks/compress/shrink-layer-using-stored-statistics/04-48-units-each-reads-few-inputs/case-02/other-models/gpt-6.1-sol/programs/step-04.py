# WHY: Recover the Gaussian covariance from exact normalization equations, without evaluating a network on inputs.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.special import ndtr, owens_t
from scipy.linalg import solve

module = r'''
import numpy as np
from scipy.special import ndtr, owens_t

def gaussian_relu_moments(g, be, R):
    # Population moments only; no input examples or network evaluations.
    a=be/g
    phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    q=phi+a*ndtr(a)
    mean=g*q
    i,j=np.triu_indices(len(g),1)
    aa,bb=a[i],a[j]
    r=np.clip(R[i,j],-1,1)
    ss=np.sqrt(np.maximum(1-r*r,1e-30))
    prob=(ndtr(aa)+ndtr(bb))/2 \
        -owens_t(aa,(bb/aa-r)/ss) \
        -owens_t(bb,(aa/bb-r)/ss) \
        -(1-np.sign(aa)*np.sign(bb))/4
    prob=np.clip(prob,0,1)
    e=(aa*bb+r)*prob \
        +aa*phi[j]*ndtr((aa-r*bb)/ss) \
        +bb*phi[i]*ndtr((bb-r*aa)/ss) \
        +ss/(2*np.pi)*np.exp(-(aa*aa-2*r*aa*bb+bb*bb)/(2*ss*ss))
    pos=r>1-1e-12
    if np.any(pos):
        low=np.minimum(aa[pos],bb[pos])
        high=np.maximum(aa[pos],bb[pos])
        prob[pos]=ndtr(low)
        e[pos]=(1+aa[pos]*bb[pos])*ndtr(low)+high*np.exp(-low*low/2)/np.sqrt(2*np.pi)
    neg=r<-1+1e-12
    if np.any(neg):
        p=np.maximum(ndtr(aa[neg])+ndtr(bb[neg])-1,0)
        prob[neg]=p
        e[neg]=np.where(aa[neg]+bb[neg]>0,
             (aa[neg]*bb[neg]-1)*p+bb[neg]*phi[i[neg]]+aa[neg]*phi[j[neg]],0)
    C=np.empty_like(R)
    C[i,j]=g[i]*g[j]*(e-q[i]*q[j])
    C[j,i]=C[i,j]
    np.fill_diagonal(C,g*g*((1+a*a)*ndtr(a)+a*phi-q*q))
    return mean,C,prob
'''
open("/work/gaussian_moments.py","w").write(module)
import sys
sys.path.insert(0,"/work")
from gaussian_moments import gaussian_relu_moments
w=np.load("/work/source_weights.npz")
l=np.load("/work/covariance_linear.npz")
S0,N=l["S0"],l["N"]
B=w["W1"]/np.sqrt(w["v1"])[:,None]
i,j=np.triu_indices(48,1)
R0=B@S0@B.T
RN=np.einsum("ai,pij,bj->pab",B,N,B)[:,i,j]
K=2*w["W2"][:,i]*w["W2"][:,j]*w["g1"][i]*w["g1"][j]
target=w["v2"]
def evaluate(t, jac=False):
    S=S0+np.einsum("p,pij->ij",t,N)
    R=B@S@B.T
    mean,C,P=gaussian_relu_moments(w["g1"],w["be1"],R)
    var=np.einsum("ji,ik,jk->j",w["W2"],C,w["W2"])
    f=(var-target)/target
    if jac:
        J=((K*P[None,:])@RN.T)/target[:,None]
        return f,J,C,mean,S
    return f

t=np.zeros(len(N))
f,J,C,mean,S=evaluate(t,True)
print("analytic hidden mean consistency:",
      np.max(np.abs(w["W2"]@mean+w["b2"]-w["m2"])))
print("independent-block covariance relative variance residual:",
      np.linalg.norm(f), "max:",np.max(np.abs(f)))
print("Jacobian singular values:",np.linalg.svd(J,compute_uv=False))
print("initial analytic C eigenvalue range:",np.linalg.eigvalsh(C)[[0,-1]])
damp=1e-3
for it in range(200):
    f,J,C,mean,S=evaluate(t,True)
    cost=float(f@f)
    if it%10==0 or np.max(np.abs(f))<1e-10:
        print("iteration",it,"cost",cost,"max residual",np.max(np.abs(f)),
              "min Sigma eigenvalue",np.linalg.eigvalsh(S)[0],"damping",damp)
    if np.max(np.abs(f))<1e-11:
        break
    H=J.T@J
    d=solve(H+damp*np.diag(np.maximum(np.diag(H),1e-12)),-J.T@f,assume_a="pos")
    alpha=1.
    accepted=False
    for ls in range(35):
        tc=t+alpha*d
        Sc=S0+np.einsum("p,pij->ij",tc,N)
        if np.linalg.eigvalsh(Sc)[0]>1e-11:
            fc=evaluate(tc)
            if fc@fc < cost:
                t=tc
                damp=max(damp*.5,1e-12)
                accepted=True
                break
        alpha*=.5
    if not accepted:
        damp*=10
        if damp>1e12:
            print("stalled")
            break
f,J,C,mean,S=evaluate(t,True)
np.savez("/work/recovered_law.npz",Sigma=S,t=t,C=C,mean_h=mean,residual=f)
print("final residual norm/max:",np.linalg.norm(f),np.max(np.abs(f)))
print("Sigma eigenvalues:",np.linalg.eigvalsh(S))
print("Sigma:\n",S)
D=w["g2"]/np.sqrt(w["v2"])
L=np.linalg.eigh(C)
root=(L[1]*np.sqrt(np.maximum(L[0],0)))@L[1].T
s=np.linalg.svd(D[:,None]*w["W2"]@root,compute_uv=False)
print("analytic expected optimal rank-12 relative error:",np.sum(s[12:]**2)/np.sum(s*s))
print("weighted singular values:",s)
