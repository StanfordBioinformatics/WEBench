# WHY: Infer sensor parameters from input summary statistics only, using a Gaussian moment model.
# This does not evaluate any network or optimize agreement with network behavior.
import numpy as np, time
from scipy.special import ndtr, ndtri
s=np.load('/work/source.npz'); e=np.load('/work/evidence.npz')
mu=s['mu']; C=e['C']; Q=s['P'].T@s['P']
planes=e['planes'].astype(int)
mean=e['deploy_x'].mean(0); S=np.cov(e['deploy_x'],rowvar=False,bias=True)
n=4; limit=4*np.pi/9
rng=np.random.default_rng(71391)
nc=32; burn=4000; steps=14000; thin=5
ij0,ij1=planes.T
def matrices(t,l):
    A=np.zeros((len(t),12,12)); D=np.zeros_like(A)
    c=np.cos(t); v=np.sin(t); g=np.exp(l)
    A[:,ij0,ij0]=g*c; A[:,ij0,ij1]=-g*v
    A[:,ij1,ij0]=g*v; A[:,ij1,ij1]=g*c
    D[:,ij0,ij0]=c/g; D[:,ij0,ij1]=v/g
    D[:,ij1,ij0]=-v/g; D[:,ij1,ij1]=c/g
    K=D.transpose(0,2,1)@Q@D
    center=mean-np.einsum('nij,j->ni',A,mu)
    trace=np.einsum('nij,ji->n',K,S)
    return A,K,center,trace
def likelihood(l,b,K,center,trace):
    d=center-b
    return -n*(2*l.sum(1)+.5*(trace+np.einsum('ni,nij,nj->n',d,K,d)))
def reflect(x,a):
    return a-np.abs((x+a)%(4*a)-2*a)
base=[]
for ij in planes:
    _,u=np.linalg.eigh(C[np.ix_(ij,ij)])
    _,v=np.linalg.eigh(S[np.ix_(ij,ij)])
    angle=np.arctan2(v[1,-1],v[0,-1])-np.arctan2(u[1,-1],u[0,-1])
    base.append((angle+np.pi/2)%np.pi-np.pi/2)
theta=reflect(np.array(base)[None,:]+rng.normal(0,.35,(nc,6)),limit)
logg=rng.uniform(-.4,.4,(nc,6))
A,K,center,trace=matrices(theta,logg)
beta=np.clip(center,-1.45,1.45)
lp=likelihood(logg,beta,K,center,trace)
scales=np.tile([.30,.16],(6,1))
accept=np.zeros(6); counts=np.zeros(6)
saved=[]; savedlp=[]
start=time.time()
for step in range(steps):
    for b in rng.permutation(6):
        t=theta.copy(); l=logg.copy()
        t[:,b]=reflect(theta[:,b]+rng.normal(0,scales[b,0],nc),limit)
        l[:,b]=reflect(logg[:,b]+rng.normal(0,scales[b,1],nc),.4)
        jumps=rng.random(nc)<.06
        t[jumps,b]=rng.uniform(-limit,limit,jumps.sum())
        Ap,Kp,cp,trp=matrices(t,l)
        lpp=likelihood(l,beta,Kp,cp,trp)
        ok=np.log(rng.random(nc))<lpp-lp
        theta[ok]=t[ok]; logg[ok]=l[ok]; A[ok]=Ap[ok]
        K[ok]=Kp[ok]; center[ok]=cp[ok]; trace[ok]=trp[ok]; lp[ok]=lpp[ok]
        accept[b]+=ok.sum(); counts[b]+=nc
    for j in rng.permutation(12):
        d=center-beta
        cond=beta[:,j]+np.einsum('ni,ni->n',K[:,j,:],d)/K[:,j,j]
        sd=1/np.sqrt(n*K[:,j,j])
        lo=ndtr((-1.5-cond)/sd); hi=ndtr((1.5-cond)/sd)
        beta[:,j]=cond+sd*ndtri(np.clip(lo+(hi-lo)*rng.random(nc),1e-14,1-1e-14))
        beta[:,j]=np.clip(beta[:,j],-1.5,1.5)
    lp=likelihood(logg,beta,K,center,trace)
    if step<burn and (step+1)%100==0:
        rate=accept/counts
        scales*=np.exp(.25*(rate[:,None]-.40))
        scales[:,0]=np.clip(scales[:,0],.08,.8)
        scales[:,1]=np.clip(scales[:,1],.05,.35)
        accept[:]=0; counts[:]=0
    if step>=burn and (step-burn)%thin==0:
        saved.append(np.concatenate([theta,logg,beta],axis=1).copy())
        savedlp.append(lp.copy())
    if (step+1)%3500==0:
        print('sweeps',step+1,'elapsed_seconds',round(time.time()-start,1))
samples=np.array(saved); logs=np.array(savedlp)
np.savez_compressed('/work/calibration_posterior.npz',samples=samples,loglik=logs,
                    mean=mean,S=S,scales=scales)
def rhat(a):
    nt,nchain,nd=a.shape
    a=np.concatenate([a[:nt//2],a[-nt//2:]],axis=1)
    nt=a.shape[0]
    within=a.var(axis=0,ddof=1).mean(0)
    between=nt*a.mean(0).var(axis=0,ddof=1)
    return np.sqrt(((nt-1)/nt*within+between/nt)/within)
flat=samples.reshape(-1,24)
print('split_Rhat',rhat(samples))
print('acceptance',accept/counts)
for name,sl,scale in [('angle_deg',slice(0,6),180/np.pi),
                      ('log_gain',slice(6,12),1),('beta',slice(12,24),1)]:
    a=flat[:,sl]*scale
    print(name,'mean',a.mean(0),'std',a.std(0))
    print(name,'5%,50%,95%',np.quantile(a,[.05,.5,.95],axis=0))
print('max loglik',logs.max())
