# WHY: Quantify bounded sensor-parameter uncertainty from summary statistics.
# This samples a moment-based parameter model, never network behavior.
import numpy as np, time
from scipy.special import ndtr, ndtri
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
F=np.load("/work/moment_fit.npz")
C,S,m,mu=M["C"],M["S"],M["m"],D["mu"]
n=int(M["n"])
Ci=np.linalg.inv(C)
planes=D["planes"].astype(int)
limit=4*np.pi/9
rng=np.random.default_rng(73051)
chains=8

def matrices(p):
    A=np.zeros((len(p),12,12))
    B=np.zeros_like(A)
    for b,(i,j) in enumerate(planes):
        c,s=np.cos(p[:,b]),np.sin(p[:,b])
        g=np.exp(p[:,6+b])
        A[:,i,i]=A[:,j,j]=g*c
        A[:,i,j]=-g*s
        A[:,j,i]=g*s
        B[:,i,i]=B[:,j,j]=c/g
        B[:,i,j]=s/g
        B[:,j,i]=-s/g
    return A,B

def nll(p,beta):
    _,B=matrices(p)
    T=B@S@B.transpose(0,2,1)
    w=np.einsum("kij,kj->ki",B,m-beta)-mu
    return (2*n*np.sum(p[:,6:],axis=1)
            +(n-1)/2*np.sum(T*Ci,axis=(1,2))
            +n/2*np.einsum("ki,ij,kj->k",w,Ci,w))

# Fisher scales for each two-dimensional angle/log-gain update.
scales=np.empty((6,2))
for b,inds in enumerate(planes):
    eig=np.linalg.eigvalsh(C[np.ix_(inds,inds)])
    scales[b]=[np.sqrt(np.prod(eig)/((n-1)*(eig[1]-eig[0])**2)),
               1/(2*np.sqrt(n-1))]
p=np.tile(F["params"],(chains,1))
p[:,:6]+=rng.normal(size=(chains,6))*.015
p[:,6:]+=rng.normal(size=(chains,6))*.015
p[:,:6]=np.clip(p[:,:6],-limit+1e-6,limit-1e-6)
p[:,6:]=np.clip(p[:,6:],-.4+1e-6,.4-1e-6)
A,B=matrices(p)
beta=np.clip(m-np.einsum("kij,j->ki",A,mu),-1.499,1.499)
step=np.full(6,1.7)
acc=np.zeros(6)
totalacc=np.zeros(6)
savedp,savedb=[],[]
start=time.time()
burn=10000
steps=40000
for it in range(steps):
    current=nll(p,beta)
    for b in range(6):
        q=p.copy()
        q[:,[b,6+b]]+=rng.normal(size=(chains,2))*scales[b]*step[b]
        valid=(np.abs(q[:,b])<=limit)&(np.abs(q[:,6+b])<=.4)
        proposed=nll(q,beta)
        accept=valid&(np.log(rng.random(chains))<current-proposed)
        p[accept]=q[accept]
        current[accept]=proposed[accept]
        acc[b]+=accept.sum()
        if it>=burn:
            totalacc[b]+=accept.sum()
    A,B=matrices(p)
    center=m-np.einsum("kij,j->ki",A,mu)
    Q=n*(B.transpose(0,2,1)@Ci@B)
    for j in rng.permutation(12):
        r=beta-center
        qjj=Q[:,j,j]
        cond=center[:,j]-(np.sum(Q[:,j,:]*r,axis=1)-qjj*r[:,j])/qjj
        sd=1/np.sqrt(qjj)
        lo=ndtr((-1.5-cond)/sd)
        hi=ndtr((1.5-cond)/sd)
        u=np.clip(lo+rng.random(chains)*(hi-lo),1e-15,1-1e-15)
        beta[:,j]=cond+sd*ndtri(u)
    if it<6000 and (it+1)%500==0:
        rate=acc/(500*chains)
        step*=np.exp(np.clip(rate-.36,-.2,.2))
        acc[:]=0
    if it>=burn and (it-burn)%6==0:
        savedp.append(p.copy())
        savedb.append(beta.copy())
ps=np.asarray(savedp)
bs=np.asarray(savedb)
# Independent-chain diagnostics, without using network outputs.
def rhat(v):
    L,K,d=v.shape
    half=L//2
    v=np.concatenate([v[:half],v[-half:]],axis=1)
    L,K,d=v.shape
    within=np.var(v,axis=0,ddof=1).mean(axis=0)
    between=L*np.var(v.mean(axis=0),axis=0,ddof=1)
    return np.sqrt(((L-1)/L*within+between/L)/within)
flatp=ps.reshape(-1,12)
flatb=bs.reshape(-1,12)
np.set_printoptions(precision=5,suppress=True,linewidth=150)
print("elapsed seconds:",time.time()-start)
print("acceptance by pair:",totalacc/((steps-burn)*chains))
print("maximum split R-hat:",max(rhat(ps).max(),rhat(bs).max()))
print("posterior angle means (degrees):",np.degrees(flatp[:,:6].mean(axis=0)))
print("posterior angle SDs (degrees):",np.degrees(flatp[:,:6].std(axis=0)))
print("posterior log-gain means:",flatp[:,6:].mean(axis=0))
print("posterior log-gain SDs:",flatp[:,6:].std(axis=0))
print("posterior offset means:",flatb.mean(axis=0))
print("posterior offset SDs:",flatb.std(axis=0))
print("log-gain 5/50/95 percentiles:\n",np.quantile(flatp[:,6:],[.05,.5,.95],axis=0))
np.savez("/work/sensor_posterior.npz",params=ps,beta=bs,scales=scales)
