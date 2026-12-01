# WHY: Set up a weight-tensor factorisation objective and verify its analytic gradient.
# No network is run, and the objective contains only products of supplied weights.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load("/work/source_weights.npz")
M=np.load("/work/metrics.npz")
w=D["conv6_w"].astype(float).reshape(128,128,7)
C=M["C5"]; rho=float(M["rho"])
# Estimate relative contractions of pooled polynomial weight tensors.
corrs=[]
for i in range(128):
    Q=w[i].T@C@w[i]
    K=np.zeros((8,8))
    for h in range(8):
        for j in range(8):
            for k in range(7):
                if not 0<=h+k-3<8: continue
                for l in range(7):
                    if 0<=j+l-3<8:
                        K[h,j]+=Q[k,l]*rho**abs(h+k-j-l)
    K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
    corrs.append(K)
corrs=np.asarray(corrs)
degree=np.arange(1,11)
contractions=np.array([np.mean(corrs**m) for m in degree])
lam=(contractions/contractions[0])**1.5
print("Polynomial tensor weights",lam)
G=.8*M["Gcov"]+.2*M["Graw"]
ev,Q=np.linalg.eigh(G)
U=Q*np.sqrt(np.maximum(ev,1e-12))[None,:]
np.savez("/work/tensor_setup.npz",U=U,G=G,lam=lam,degree=degree)
code=r'''
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
N=np.load("/work/folded.npz")
SET=np.load("/work/tensor_setup.npz")
U=SET["U"]; G=SET["G"]; lam=SET["lam"]; degrees=SET["degree"]
gamma=D["bn6_gamma"].astype(float)
beta=D["bn6_beta"].astype(float)
A=N["F"]*gamma[None,:]
ts=beta/gamma
k=20; dim=U.shape[1]
def coeff(t):
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    hs=[]; dhs=[]
    for m in degrees:
        if m==1:
            hs.append(ndtr(t)); dhs.append(phi)
        else:
            hs.append(phi*eval_hermitenorm(m-2,-t)/np.sqrt(factorial(m)))
            dhs.append(phi*eval_hermitenorm(m-1,-t)/np.sqrt(factorial(m)))
    return np.asarray(hs),np.asarray(dhs)
hs,_=coeff(ts)
SS=np.stack([A*hs[q][None,:] for q in range(len(degrees))])
const_terms=np.array([lam[q]*np.sum((SS[q].T@SS[q])*(G**m)) for q,m in enumerate(degrees)])
const=const_terms.sum()
ridge=2e-5
def calc(x,details=False):
    Z=x[:k*dim].reshape(k,dim)
    norm=np.linalg.norm(Z,axis=1)
    V=Z/norm[:,None]
    t=x[k*dim:]
    hc,dhc=coeff(t)
    C=U@V.T; J=V@V.T
    K=0.0*np.eye(k); T=np.zeros((128,k))
    cp=[]; jp=[]
    for q,m in enumerate(degrees):
        cp.append(C**m); jp.append(J**m)
        K+=lam[q]*np.outer(hc[q],hc[q])*jp[-1]
        T+=lam[q]*(SS[q]@cp[-1])*hc[q][None,:]
    K+=ridge*np.eye(k)
    B=cho_solve(cho_factor(K,lower=True),T.T).T
    value=const-np.sum(B*T)
    H=B.T@B
    dC=np.zeros_like(C); dJ=np.zeros_like(J); dt=np.zeros(k)
    terms=[]
    for q,m in enumerate(degrees):
        Cross=SS[q].T@B
        Hq=H*np.outer(hc[q],hc[q])
        dC+=-2*lam[q]*m*(Cross*hc[q][None,:])*(C**(m-1))
        dJ+=lam[q]*m*Hq*(J**(m-1))
        dt+=2*lam[q]*dhc[q]*((H*jp[q])@hc[q]-np.sum(Cross*cp[q],axis=0))
        terms.append(const_terms[q]+lam[q]*(np.sum(Hq*jp[q])-2*np.sum(Cross*hc[q][None,:]*cp[q])))
    dV=dC.T@U+2*dJ@V
    dZ=(dV-V*np.sum(V*dV,axis=1)[:,None])/norm[:,None]
    grad=np.r_[dZ.ravel(),dt]
    if details:
        return value, B,V,t,np.asarray(terms)
    return value,grad
def init(seed):
    rng=np.random.default_rng(seed)
    # Spherical weight clustering is only an initialisation of the tensor decomposition.
    centers=[rng.integers(128)]
    while len(centers)<k:
        d=np.maximum(1-(U@U[centers].T).max(1),0)
        d[centers]=0
        centers.append(rng.choice(128,p=d/d.sum()))
    V=U[centers].copy()
    importance=np.linalg.norm(A,axis=0)
    for it in range(30):
        ids=np.argmax(U@V.T,axis=1)
        for j in range(k):
            mask=ids==j
            if mask.any():
                V[j]=np.sum(U[mask]*importance[mask,None],axis=0)
                V[j]/=np.linalg.norm(V[j])
    t=np.full(k,np.mean(ts))
    return np.r_[V.ravel(),t]
def save_candidate(x,path):
    value,B,V,t,terms=calc(x,True)
    R=V@np.linalg.pinv(U)
    cv=(R@(N["V"]/gamma[:,None])).reshape(k,128,7,1)
    cb=R@((N["b"]-beta)/gamma)+t
    phi=np.exp(-ts*ts/2)/np.sqrt(2*np.pi)
    means=gamma*(phi+ts*ndtr(ts))
    phi_c=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    mc=phi_c+t*ndtr(t)
    fb=N["fb"]+N["F"]@means-B@mc
    np.savez(path,conv6_w=cv.astype(np.float64),conv6_b=cb.astype(np.float64),
             fc1_w=B.astype(np.float64),fc1_b=fb.astype(np.float64))
    return dict(loss=value,relative=value/const,terms=terms,threshold=t,
                mapnorm=np.linalg.norm(R,axis=1),convnorm=np.linalg.norm(cv.reshape(k,-1),axis=1),
                outnorm=np.linalg.norm(B,axis=0),bias=fb)
'''
open("/work/tensor_compress.py","w").write(code)
import sys
sys.path.insert(0,"/work")
import tensor_compress as T
x=T.init(1)
value,grad=T.calc(x)
rng=np.random.default_rng(33)
direction=rng.normal(size=x.size); direction/=np.linalg.norm(direction)
h=1e-5
fd=(T.calc(x+h*direction)[0]-T.calc(x-h*direction)[0])/(2*h)
print("Weight tensor total",T.const,"initial loss",value)
print("Gradient verification: analytical, finite difference",grad@direction,fd)
print("Tensor norm components",T.const_terms)
