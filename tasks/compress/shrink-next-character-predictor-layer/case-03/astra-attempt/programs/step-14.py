# WHY: Improve the weight-only input metric using cross-head positional alignment, not behavioral measurements.
import numpy as np, math
from scipy.special import logsumexp, ndtr, eval_hermitenorm
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
old=np.load('/work/tensor_setup_downstream.npz')
d=128; P=np.eye(d)-np.ones((d,d))/d
prior=old['prior']; E=w['tok_emb']; F=w['pos_emb']
me=prior@E; mf=F.mean(0)
Ce=E.T@(prior[:,None]*E)-np.outer(me,me)
Cf=(F-mf).T@(F-mf)/len(F); mu=me+mf
s1=np.sqrt(np.trace(P@(Ce+Cf+np.outer(mu,mu))@P)/d+1e-5)
L1=P@np.diag(w['l0_ln1_g'])/s1
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
Oa=w['l0_attn_proj_w']; beta1=w['l0_ln1_b']
Hs=[]; maps=[]
for j in range(4):
    sl=slice(32*j,32*(j+1));q=Q[:,sl];k=K[:,sl]
    # Averaged bilinear parameter coefficients, not scores from any input sequence.
    qm=(me@L1+beta1)@q+bq[sl]
    positional=(F@L1@q+qm)@(F@L1@k).T/np.sqrt(32)
    # Remove row constants before averaging unequal-length diagonals.
    positional-=positional.mean(axis=1,keepdims=True)
    lag=np.array([np.diagonal(positional,offset=-l).mean() for l in range(128)])
    # Shrink sparsely supported long-lag summaries to their common tail mean.
    support=np.arange(128,0,-1)
    tail=lag[32:96].mean()
    lag=(support*lag+8*tail)/(support+8)
    H=np.zeros((128,128))
    for t in range(128):
        l=np.arange(t+1)
        a=np.exp(lag[l]-logsumexp(lag[l]))
        H[t,t-l]=a
    Hs.append(H)
    maps.append(L1@V[:,sl]@Oa[sl])
    print('head',j,'lag coefficients first12',np.round(lag[:12],3),
          'mean diagonal',np.trace(H)/128,'squared norm / 128',np.sum(H*H)/128,
          'average lag',sum(np.sum(np.diagonal(H,offset=-l))*l for l in range(128))/128)
# Token covariance is computed from contractions of the fixed convolution maps.
Ct=Ce.copy()
for j in range(4):
    a=np.trace(Hs[j])/128
    Ct+=a*(Ce@maps[j]+maps[j].T@Ce)
for j in range(4):
    for k in range(4):
        a=np.sum(Hs[j]*Hs[k])/128
        Ct+=a*maps[j].T@Ce@maps[k]
# Positional contribution is a product of learned parameter matrices and fixed design maps.
Flinear=F.copy()
for H,T in zip(Hs,maps): Flinear+=H@F@T
mp=Flinear.mean(0); Fc=Flinear-mp
Cp=Fc.T@Fc/128
offset=beta1@V@Oa+bv@Oa+w['l0_attn_proj_b']
mean=me@(np.eye(d)+sum(maps))+mp+offset
Craw=(Ct+Cp); Craw=(Craw+Craw.T)/2
s2=np.sqrt(np.trace(P@(Craw+np.outer(mean,mean))@P)/d+1e-5)
mz=mean@P/s2
Cz=P@Craw@P/s2**2
Cz=.97*Cz+.03*np.trace(Cz)/127*P
Z=old['Z']; ev,U=np.linalg.eigh(Z.T@Cz@Z)
L=(U*np.sqrt(np.maximum(ev,1e-10)))@U.T
Li=(U/np.sqrt(np.maximum(ev,1e-10)))@U.T
g=w['l0_ln2_g']; hcenter=mz*g+w['l0_ln2_b']
N=L@Z.T@(g[:,None]*w['l0_mlp_in_w'])
c=hcenter@w['l0_mlp_in_w']+w['l0_mlp_in_b']
def cf(c,v,nmax):
    s=np.sqrt(1+v);u=c/s;ph=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*ph,ndtr(u)+c/s**3*ph]
    for n in range(2,nmax+1):
        f.append((-1.)**n*ph/s**(n-1)*(eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.array(f)
S=N.T@N;fs=cf(c,np.diag(S),10);G=old['G']
R=np.zeros_like(G);power=np.ones_like(S)
for k in range(8):
    if k:power=power*S/k
    R+=G*power*np.outer(fs[k+1],fs[k+1])
ev,U=np.linalg.eigh(N@R@N.T);U=U[:,-20:][:,::-1]
data={k:old[k] for k in old.files}
data.update(N=N,c=c,L=L,Li=Li,hcenter=hcenter,U=U,B=U.T@N,Cz=Cz,mz=mz)
np.savez('/work/tensor_setup_convolution.npz',**data)
np.savez('/work/convolution_metric.npz',mean=mean,cov=Craw,H=np.array(Hs),maps=np.array(maps))
print('cross-head overlap matrix',np.array([[np.sum(a*b)/128 for b in Hs] for a in Hs]))
print('raw metric trace/token/position',np.trace(Craw),np.trace(Ct),np.trace(Cp),'scale',s2)
print('retained tensor-gradient energy',ev[-20:].sum()/ev.sum())
A=(Z@Li@U)/g[:,None]; B=U.T@N;b=c-hcenter@(A@B)
np.savez('/work/convolution_init.npz',A=A,B=B,b_in=b)
