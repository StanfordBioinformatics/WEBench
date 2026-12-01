# WHY: Sample uncertainty in sensor parameters using only the Gaussian mean/covariance likelihood and stated bounds.
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from moment_model import calc,C,S,m,mu,pairs,lo,hi,n
rng=np.random.default_rng(718304)
pmap=np.load("/work/moment_map.npz")["parameters"]
# Check the moment objective's analytic gradient.
val,g=calc(pmap)
gnum=np.zeros(24)
for j in range(24):
    d=np.zeros(24); d[j]=1e-6
    gnum[j]=(calc(pmap+d,False)[0]-calc(pmap-d,False)[0])/2e-6
print("moment-gradient check max error:",np.max(np.abs(g[0]-gnum)))
A=np.zeros((12,12))
for b,ij in enumerate(pairs):
    c=np.cos(pmap[b]); s=np.sin(pmap[b]); r=np.exp(pmap[b+6])
    A[np.ix_(ij,ij)]=r*np.array([[c,-s],[s,c]])
scale=np.empty(24)
for b,ij in enumerate(pairs):
    ev=np.linalg.eigvalsh(C[np.ix_(ij,ij)])
    scale[b]=np.sqrt(np.prod(ev)/(n*(ev[1]-ev[0])**2))
scale[6:12]=1/np.sqrt(4*n)
scale[12:]=np.sqrt(np.diag(A@C@A.T)/n)
ql=lo/scale; qh=hi/scale; width=qh-ql

def reflect(q,p=None):
    t=(q-ql)/width
    qq=ql+width*(1-np.abs(np.mod(t,2)-1))
    if p is None: return qq
    return qq,p*np.where(np.mod(np.floor(t),2)==0,1.,-1.)

nc=64
q=reflect(pmap/scale+rng.normal(0,.25,(nc,24)))
u,gg=calc(q*scale); gg*=scale
step=.20; warm=1200; ndraw=6000; thin=3
samples=[]; accepts=[]; adaptation=[]
start=time.time()
for it in range(warm+ndraw):
    v=rng.normal(size=q.shape); oldv=v.copy()
    qq=q.copy(); vv=v-.5*step*gg
    L=int(rng.integers(7,14))
    for k in range(L):
        qq,vv=reflect(qq+step*vv,vv)
        uu,gr=calc(qq*scale); gr*=scale
        if k<L-1: vv-=step*gr
    vv-=.5*step*gr
    loga=u-uu+.5*np.sum(oldv*oldv-vv*vv,axis=1)
    prob=np.exp(np.minimum(loga,0))
    take=np.log(rng.random(nc))<loga
    q[take]=qq[take]; u[take]=uu[take]; gg[take]=gr[take]
    accepts.append(np.mean(take))
    if it<warm:
        adaptation.append(prob.mean())
        if (it+1)%50==0:
            step*=np.exp(.6*(np.mean(adaptation[-50:])-.82))
            step=float(np.clip(step,.05,.5))
    elif (it-warm)%thin==0:
        samples.append((q*scale).copy())
arr=np.stack(samples)
flat=arr.reshape(-1,24)
# Split-chain diagnostic.
half=len(arr)//2
chains=np.concatenate([arr[:half],arr[-half:]],axis=1)
within=chains.var(axis=0,ddof=1).mean(axis=0)
between=half*chains.mean(axis=0).var(axis=0,ddof=1)
rhat=np.sqrt(((half-1)/half*within+between/half)/within)
print("seconds:",round(time.time()-start,2),"step:",step,"acceptance:",np.mean(accepts[warm:]))
print("max split Rhat:",rhat.max())
print("posterior angle means:",flat[:,:6].mean(axis=0))
print("posterior angle SD:",flat[:,:6].std(axis=0))
print("posterior gain means:",np.exp(flat[:,6:12]).mean(axis=0))
print("posterior log-gain SD:",flat[:,6:12].std(axis=0))
print("posterior offset means:",flat[:,12:].mean(axis=0))
print("posterior offset SD:",flat[:,12:].std(axis=0))
print("parameter 5%,50%,95% quantiles:\n",np.quantile(flat,[.05,.5,.95],axis=0))
np.savez("/work/sensor_posterior.npz",samples=arr,scale=scale,rhat=rhat,step=step)
