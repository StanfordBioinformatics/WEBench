# WHY: Refine an analytic kernel metric from folded weight scales and known padding.
# All objectives are functions of the supplied weight/bias tensors; no network is run.
import numpy as np
from scipy.optimize import least_squares
w=np.asarray(W["conv1_w"],float).reshape(32,3,15)
b=np.asarray(W["conv1_b"],float)
v=np.asarray(W["conv2_w"],float)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=coords[:,None,:]-coords[None,:,:]
centres=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
valid=np.all((centres[:,None,:]+coords[None,:,:]>=0)&
             (centres[:,None,:]+coords[None,:,:]<64),axis=2).astype(float)
m=valid.mean(0); A=valid.T@valid/len(valid)
D=np.einsum("ocs,s->oc",w,m)
def bias_res(t):
    return b + D@t[:3]-t[3]
mf=least_squares(bias_res,[-.12,-.2,-.4,-.12],loss="soft_l1",f_scale=.08)
mu=mf.x[:3]
print("Bias-tensor diagnostic: mean parameter",mu,"common offset",mf.x[3],
      "residual RMS",np.sqrt(np.mean(bias_res(mf.x)**2)))
boundary_mean_gram=np.outer(mu,mu)[:,:,None,None]*(A-np.outer(m,m))[None,None,:,:]
boundary_term=np.einsum("ocs,cdst,odt->o",w,boundary_mean_gram,w)

N=256
freq=2*np.pi*np.fft.fftfreq(N)
r2=freq[:,None]**2+freq[None,:]**2
def spatial(alpha,blur,cutoff):
    spec=(r2+cutoff**2)**(-alpha/2)*np.exp(-blur**2*r2)
    cov=np.fft.ifft2(spec).real;cov/=cov[0,0]
    return cov[delta[:,:,0]%N,delta[:,:,1]%N]
def chol(t):
    return np.array([[np.exp(t[0]),0,0],
                     [t[1],np.exp(t[2]),0],
                     [t[3],t[4],np.exp(t[5])]])
z=np.load("/work/metric_grid.npz")
best=int(np.argmin(z["scores"][:,0]))
L=np.linalg.cholesky(z["covariances"][best])
tc=[np.log(L[0,0]),L[1,0],np.log(L[1,1]),L[2,0],L[2,1],np.log(L[2,2])]
vnorm=v/np.sqrt((v*v).sum((1,2,3),keepdims=True))
all_results=[]
for proxy_name,proxy in [
    ("raw",(v*v).sum((0,2,3))),
    ("balanced",(vnorm*vnorm).sum((0,2,3)))]:
    logproxy=np.log(proxy);logproxy-=logproxy.mean()
    for free_cutoff in [False,True]:
        def unpack(t):
            C=chol(t[:6])@chol(t[:6]).T
            alpha,blur,beta=t[6:9]
            cutoff=np.exp(t[9]) if free_cutoff else .06
            return C,alpha,blur,beta,cutoff
        def objective(t):
            C,alpha,blur,beta,cutoff=unpack(t)
            K=spatial(alpha,blur,cutoff)
            gram=np.einsum("ocs,st,odt->ocd",w,A*K,w)
            energy=np.einsum("ocd,cd->o",gram,C)+boundary_term
            return np.log(energy)-beta*logproxy
        t0=np.array(tc+[2.7,.35,.6]+([np.log(.06)] if free_cutoff else []))
        low=[-4,-4,-4,-4,-4,-4,1.5,0,0]+([np.log(.015)] if free_cutoff else [])
        high=[2,4,2,4,4,2,3.7,1.0,1.4]+([np.log(.4)] if free_cutoff else [])
        fit=least_squares(objective,t0,bounds=(low,high),loss="soft_l1",
                          f_scale=.07,max_nfev=220,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        C,alpha,blur,beta,cutoff=unpack(fit.x)
        K=spatial(alpha,blur,cutoff)
        err=objective(fit.x)
        print(proxy_name,"free cutoff",free_cutoff,
              "alpha/blur/beta/cutoff",np.round([alpha,blur,beta,cutoff],5),
              "RMS",np.sqrt(np.mean(err**2)))
        print("RGB std",np.sqrt(np.diag(C)),"neighbor metric",K[7,8])
        print("residuals",np.round(err,3))
        all_results.append((proxy_name,free_cutoff,alpha,blur,beta,cutoff,C,K,err))
np.savez("/work/refined_metrics.npz",
    parameters=np.array([[r[2],r[3],r[4],r[5]] for r in all_results]),
    C=np.array([r[6] for r in all_results]),
    K=np.array([r[7] for r in all_results]),
    residuals=np.array([r[8] for r in all_results]),
    mu=mu,A=A,m=m)
