# WHY: Quantify sensor-transform uncertainty using only supplied means, covariances, and parameter bounds.
import numpy as np
from scipy.optimize._numdiff import approx_derivative
import time
start=time.time()
D=np.load("/work/evidence.npz"); N=np.load("/work/source.npz")
fits=np.load("/work/moment_fits.npz")
C=D["C"]; S=D["cov"]; m=D["mean"]; mu=N["mu"]
pairs=D["planes"].astype(int); n=len(D["X"]); K=np.linalg.inv(C)
i,j=pairs[:,0],pairs[:,1]
lim=4*np.pi/9
lower=np.r_[np.full(6,-lim),np.full(6,-.4),np.full(12,-1.5)]
upper=-lower
def value_grad(q):
    q=np.atleast_2d(q); k=len(q)
    ec=np.exp(-q[:,6:12])*np.cos(q[:,:6])
    es=np.exp(-q[:,6:12])*np.sin(q[:,:6])
    B=np.zeros((k,12,12))
    B[:,i,i]=ec; B[:,i,j]=es; B[:,j,i]=-es; B[:,j,j]=ec
    v=m-q[:,12:]
    d=np.einsum("bij,bj->bi",B,v)-mu
    kd=d@K.T
    KBS=K@B@S
    val=n/2*(4*q[:,6:12].sum(axis=1)+
             np.einsum("bij,bij->b",KBS,B)+np.einsum("bi,bi->b",d,kd))
    G=n*(KBS+kd[:,:,None]*v[:,None,:])
    grad=np.empty_like(q)
    grad[:,:6]=-es*(G[:,i,i]+G[:,j,j])+ec*(G[:,i,j]-G[:,j,i])
    grad[:,6:12]=2*n-ec*(G[:,i,i]+G[:,j,j])-es*(G[:,i,j]-G[:,j,i])
    grad[:,12:]=-n*np.einsum("bij,bi->bj",B,kd)
    return val,grad
mapq=fits["jointfit"]
num=approx_derivative(lambda q:value_grad(q)[0],mapq,method="3-point").ravel()
ana=value_grad(mapq)[1][0]
print("likelihood gradient max absolute discrepancy:",np.max(np.abs(num-ana)))
A=np.zeros((12,12))
for b,ix in enumerate(pairs):
    c,s=np.cos(mapq[b]),np.sin(mapq[b])
    A[np.ix_(ix,ix)]=np.exp(mapq[b+6])*np.array([[c,-s],[s,c]])
angs=[]
for ix in pairs:
    ev=np.linalg.eigvalsh(C[np.ix_(ix,ix)])
    angs.append(np.sqrt(ev.prod()/n)/(ev[1]-ev[0]))
scale=np.r_[angs,np.full(6,1/np.sqrt(4*n)),np.sqrt(np.diag(A@C@A.T)/n)]
lo=lower/scale; hi=upper/scale
rng=np.random.default_rng(607413)
chains=8; burn=2000; steps=6000; thin=3
q=np.clip(mapq+rng.normal(size=(chains,24))*scale*.4,
          lower+1e-5,upper-1e-5)/scale
def vg(z):
    v,g=value_grad(z*scale)
    return v,g*scale
v,g=vg(q)
eps=.20
kept=[]; accept_total=np.zeros(chains); win=[]
for iteration in range(burn+steps):
    p=rng.normal(size=q.shape)
    pn=p.copy(); qn=q.copy(); gn=g.copy(); vn=v.copy()
    pn-=.5*eps*gn
    L=int(rng.integers(12,24))
    for l in range(L):
        raw=qn+eps*pn
        # Specular reflection preserves Hamiltonian dynamics at the hard bounds.
        width=hi-lo
        rr=np.mod(raw-lo,2*width)
        reflected=rr>width
        qn=lo+np.where(reflected,2*width-rr,rr)
        pn=np.where(reflected,-pn,pn)
        vn,gn=vg(qn)
        pn-=(.5 if l==L-1 else 1.)*eps*gn
    delta=v-vn+.5*np.sum(p*p-pn*pn,axis=1)
    ap=np.exp(np.minimum(delta,0.))
    accepted=rng.random(chains)<ap
    q[accepted]=qn[accepted]; v[accepted]=vn[accepted]; g[accepted]=gn[accepted]
    if iteration<burn:
        win.extend(ap.tolist())
        if (iteration+1)%100==0:
            rate=np.mean(win); win=[]
            eps*=np.exp(.25*(rate-.87))
            eps=float(np.clip(eps,.05,.5))
    else:
        accept_total+=accepted
        if (iteration-burn)%thin==0:
            kept.append((q*scale).copy())
samples=np.asarray(kept)  # draws, chains, parameters
flat=samples.reshape(-1,24)
half=np.concatenate([samples[:len(samples)//2],samples[len(samples)//2:]],axis=1)
T=len(half)
within=half.var(axis=0,ddof=1).mean(axis=0)
between=T*half.mean(axis=0).var(axis=0,ddof=1)
rhat=np.sqrt(((T-1)/T*within+between/T)/within)
np.set_printoptions(precision=6,suppress=True)
print("elapsed seconds:",time.time()-start)
print("final HMC step:",eps,"acceptance:",accept_total/steps)
print("maximum split Rhat:",rhat.max())
print("posterior angles degrees:",flat[:,:6].mean(axis=0)*180/np.pi)
print("angle SD degrees:",flat[:,:6].std(axis=0)*180/np.pi)
print("posterior log gains:",flat[:,6:12].mean(axis=0))
print("log gain SD:",flat[:,6:12].std(axis=0))
print("posterior beta:",flat[:,12:].mean(axis=0))
print("beta SD:",flat[:,12:].std(axis=0))
print("parameter posterior 5th and 95th percentiles:\n",np.quantile(flat,[.05,.95],axis=0))
np.savez("/work/sensor_posterior.npz",samples=samples,scale=scale,rhat=rhat,
         acceptance=accept_total/steps,step=eps)
