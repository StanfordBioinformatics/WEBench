# WHY: Implement the pooled convolution weight-tensor objective and check its gradient.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
code=r'''
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor,cho_solve
D=np.load("/work/source_weights.npz")
N=np.load("/work/folded.npz")
P=np.load("/work/pooled_setup.npz")
O=np.load("/work/output_metric.npz")
G=P["G"]; root=P["root"]; invroot=P["invroot"]; E=P["profile"]
lam=P["lam"]; degrees=np.arange(1,len(lam)+1)
gamma=D["bn6_gamma"].astype(float); beta=D["bn6_beta"].astype(float)
A=(O["L"]@N["F"])*gamma[None,:]
Haa=A.T@A
k=20; dim=128; ridge=2e-5
Gdiag=np.stack([G[h,h] for h in range(8)])
sd_s=np.sqrt(np.stack([np.diag(G[h,h]) for h in range(8)],axis=1))
mu_s=E+(beta/gamma)[:,None]
def coeff(sd,mu):
    t=mu/sd
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    cs=[]; cms=[]; css=[]
    for m in degrees:
        if m==1:
            h=ndtr(t); dh=phi
        else:
            h=phi*eval_hermitenorm(m-2,-t)/np.sqrt(factorial(m))
            dh=phi*eval_hermitenorm(m-1,-t)/np.sqrt(factorial(m))
        cs.append(sd**(1-m)*h)
        cms.append(sd**(-m)*dh)
        css.append(sd**(-m)*((1-m)*h-t*dh))
    return np.asarray(cs),np.asarray(cms),np.asarray(css)
cs,_,_=coeff(sd_s,mu_s)
Kss=np.zeros((128,128))
const_terms=[]
for a,m in enumerate(degrees):
    Kpart=lam[a]/64*np.einsum("ih,jq,hqij->ij",cs[a],cs[a],G**m,optimize=True)
    Kss+=Kpart
    const_terms.append(np.sum(Haa*Kpart))
const_terms=np.array(const_terms)
const=const_terms.sum()
def calc(x,details=False):
    Z=x[:k*dim].reshape(k,dim)
    norm=np.linalg.norm(Z,axis=1)
    V=Z/norm[:,None]
    R=V@invroot
    t=x[k*dim:]
    Gsc=(G.reshape(64*128,128)@R.T).reshape(8,8,128,k)
    Gcc=np.einsum("ji,hqil->hqjl",R,Gsc,optimize=True)
    sd=np.sqrt(np.stack([np.diag(Gcc[h,h]) for h in range(8)],axis=1))
    mu=R@E+t[:,None]
    cc,cm,cd=coeff(sd,mu)
    Kcross=np.zeros((128,k)); Kcomp=np.zeros((k,k))
    CP=[]; JP=[]
    for a,m in enumerate(degrees):
        cp=Gsc**m; jp=Gcc**m
        CP.append(cp); JP.append(jp)
        Kcross+=lam[a]/64*np.einsum("ih,jq,hqij->ij",cs[a],cc[a],cp,optimize=True)
        Kcomp+=lam[a]/64*np.einsum("jh,lq,hqjl->jl",cc[a],cc[a],jp,optimize=True)
    Kcomp+=ridge*np.eye(k)
    T=A@Kcross
    B=cho_solve(cho_factor(Kcomp,lower=True),T.T).T
    value=const-np.sum(B*T)
    Hsc=A.T@B; Hcc=B.T@B
    dGsc=np.zeros_like(Gsc); dGcc=np.zeros_like(Gcc)
    dmu=np.zeros_like(mu); dsd=np.zeros_like(sd)
    terms=[]
    for a,m in enumerate(degrees):
        fac=lam[a]/64
        Cweight=Hsc[None,None,:,:]*cs[a].T[:,None,:,None]*cc[a].T[None,:,None,:]
        Jweight=Hcc[None,None,:,:]*cc[a].T[:,None,:,None]*cc[a].T[None,:,None,:]
        dGsc+=-2*fac*m*Cweight*(Gsc**(m-1))
        dGcc+=fac*m*Jweight*(Gcc**(m-1))
        dc=-2*fac*np.einsum("ij,ih,hqij->jq",Hsc,cs[a],CP[a],optimize=True)
        dc+=2*fac*np.einsum("jl,lq,hqjl->jh",Hcc,cc[a],JP[a],optimize=True)
        dmu+=dc*cm[a]; dsd+=dc*cd[a]
        terms.append(const_terms[a]+fac*(np.sum(Jweight*JP[a])-2*np.sum(Cweight*CP[a])))
    dR=dGsc.reshape(64*128,k).T@G.reshape(64*128,128)
    dR+=2*np.einsum("hqjl,hqil->ji",dGcc,Gsc,optimize=True)
    dR+=np.einsum("jh,hji->ji",dsd/sd,np.einsum("ji,hin->hjn",R,Gdiag,optimize=True),optimize=True)
    dR+=dmu@E.T
    dt=dmu.sum(axis=1)
    dV=dR@invroot.T
    dZ=(dV-V*np.sum(V*dV,axis=1)[:,None])/norm[:,None]
    grad=np.r_[dZ.ravel(),dt]
    if details: return value,B,R,t,np.asarray(terms),sd,mu
    return value,grad
def from_old(x):
    old=np.load("/work/tensor_setup.npz")
    Z=x[:k*dim].reshape(k,dim)
    V=Z/np.linalg.norm(Z,axis=1)[:,None]
    R=V@np.linalg.pinv(old["U"])
    Z=R@root
    norm=np.linalg.norm(Z,axis=1)
    return np.r_[(Z/norm[:,None]).ravel(),x[k*dim:]/norm]
def rectmean(sd,mu):
    t=mu/sd
    return sd*np.exp(-t*t/2)/np.sqrt(2*np.pi)+mu*ndtr(t)
def save_candidate(x,path):
    value,B,R,t,terms,sd,mu=calc(x,True)
    B=O["Linv"]@B
    cv=(R@(N["V"]/gamma[:,None])).reshape(k,128,7,1)
    cb=R@((N["b"]-beta)/gamma)+t
    ms=gamma*rectmean(sd_s,mu_s).mean(axis=1)
    mc=rectmean(sd,mu).mean(axis=1)
    fb=N["fb"]+N["F"]@ms-B@mc
    np.savez(path,conv6_w=cv.astype(float),conv6_b=cb.astype(float),
             fc1_w=B.astype(float),fc1_b=fb.astype(float))
    return dict(loss=value,relative=value/const,terms=terms,threshold=t,
                mapnorm=np.linalg.norm(R,axis=1),outnorm=np.linalg.norm(B,axis=0),
                bias=fb)
'''
open("/work/pooled_compress.py","w").write(code)
import sys,time
sys.path.insert(0,"/work")
import pooled_compress as T
x=T.from_old(np.load("/work/best_out_x.npy"))
start=time.time()
v,g=T.calc(x)
rng=np.random.default_rng(993)
direction=rng.normal(size=x.size); direction/=np.linalg.norm(direction)
delta=1e-5
fd=(T.calc(x+delta*direction)[0]-T.calc(x-delta*direction)[0])/(2*delta)
print("Pooled weight tensor norm",T.const,"components",T.const_terms)
print("Initial loss",v,"relative",v/T.const)
print("Gradient check: analytical, finite difference",g@direction,fd)
print("Three evaluations, seconds",time.time()-start)
np.save("/work/pooled_initial_x.npy",x)
