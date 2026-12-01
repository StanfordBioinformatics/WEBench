
import numpy as np
from scipy.special import ndtr, gammaln
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
S=np.load("/work/balanced_setup.npz")
U=S["U"]; F=S["F"]; L=S["L"]; gam=S["gam"]; bet=S["bet"]
N=16
def coeff(t):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    he=[np.ones_like(t),-t]
    for j in range(1,N):
        he.append(-t*he[-1]-j*he[-2])
    c=[ndtr(t)]; dc=[phi]
    for n in range(2,N+1):
        fac=np.exp(-0.5*gammaln(n+1))
        c.append(phi*he[n-2]*fac)
        dc.append(phi*he[n-1]*fac)
    return np.array(c),np.array(dc),phi+t*ndtr(t)
cs,_,mus=coeff(bet/gam)
cs=cs*gam[None,:]; mus=mus*gam
Z=np.array([L@(F*c[None,:]) for c in cs])
R=U@U.T
const=sum(np.sum((z.T@z)*R**p) for p,z in enumerate(Z,1))
ridge=1e-6

terms=[(n,n-1,1.0) for n in range(1,N+1)]
terms += [(0,n-1,1.0) for n in range(2,N+1,2)]
const=sum(w*np.sum((Z[i].T@Z[i])*R**p) for p,i,w in terms)
def calc(x,details=False):
    X=x[:2560].reshape(20,128); t=x[2560:]
    norm=np.linalg.norm(X,axis=1,keepdims=True); V=X/norm
    c,dc,mut=coeff(t)
    P=U@V.T; Q=V@V.T
    PP=[np.ones_like(P)]; QQ=[np.ones_like(Q)]
    for n in range(1,N+1):
        PP.append(PP[-1]*P); QQ.append(QQ[-1]*Q)
    K=ridge*np.eye(20); H=np.zeros((128,20))
    for p,i,w in terms:
        a=c[i]; z=Z[i]
        K+=w*np.outer(a,a)*QQ[p]
        H+=w*(z@PP[p])*a[None,:]
    fac=cho_factor(K,lower=True,check_finite=False)
    B=cho_solve(fac,H.T,check_finite=False).T
    BB=B.T@B
    loss=const-np.sum(H*B)
    DP=np.zeros_like(P); DQ=np.zeros_like(Q); gt=np.zeros(20)
    for p,i,w in terms:
        z=Z[i]; a=c[i]; da=dc[i]
        ZB=z.T@B
        if p:
            DP+=-2*w*p*PP[p-1]*ZB*a[None,:]
            DQ+=w*p*QQ[p-1]*BB*np.outer(a,a)
        ga=-2*np.sum(ZB*PP[p],axis=0)+2*(BB*QQ[p])@a
        gt+=w*ga*da
    G=DP.T@U+2*DQ@V
    G=(G-np.sum(G*V,axis=1,keepdims=True)*V)/norm
    if details:
        H0=np.zeros((128,20))
        for p,i,w in terms:
            H0+=w*((F*cs[i][None,:])@PP[p])*c[i][None,:]
        Bout=cho_solve(fac,H0.T,check_finite=False).T
        losses=[]
        for p,i,w in terms:
            z=Z[i]; a=c[i]
            losses.append(float(w*(np.sum((z.T@z)*R**p)
                -2*np.sum((z.T@B)*PP[p]*a[None,:])
                +np.sum(BB*QQ[p]*np.outer(a,a)))))
        return loss,V,Bout,t,mut,np.array(losses)
    return loss,np.r_[G.ravel(),gt]
def initialization(seed):
    rng=np.random.default_rng(seed)
    weights=np.sum(Z[0]**2,axis=0)
    inds=[int(rng.choice(128,p=weights/weights.sum()))]
    for j in range(1,20):
        dist=np.maximum(1-np.max(R[:,inds],axis=1),0)
        prob=weights*dist**2; prob[inds]=0
        inds.append(int(rng.choice(128,p=prob/prob.sum())))
    V=U[inds].copy()
    for _ in range(25):
        lab=np.argmax(U@V.T,axis=1)
        for j in range(20):
            ix=np.where(lab==j)[0]
            if len(ix):
                V[j]=weights[ix]@U[ix]; V[j]/=np.linalg.norm(V[j])
    return np.r_[V.ravel(),np.full(20,0.4)]
bounds=[(None,None)]*2560+[(-1.0,8.0)]*20
