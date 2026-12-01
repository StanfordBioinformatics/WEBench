# WHY: Correct row-offset contamination in the positional weight metric and account for position-dependent parameter scales.
import numpy as np, math
from scipy.special import logsumexp, ndtr, eval_hermitenorm
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
old=np.load('/work/tensor_setup_downstream.npz')
stats=np.load('/work/position_scale_statistics.npz')
d=128;P=np.eye(d)-np.ones((d,d))/d
scales=stats['scales'];R=stats['R'];Ce=stats['Ce'];me=stats['me']
F=w['pos_emb'];g1=w['l0_ln1_g'];beta1=w['l0_ln1_b']
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
Oa=w['l0_attn_proj_w']
Hs=[];maps=[];lags=[]
for j in range(4):
    sl=slice(32*j,32*(j+1))
    score=(R@Q[:,sl]+beta1@Q[:,sl]+bq[sl])@(R@K[:,sl]).T/np.sqrt(32)
    score-=np.diag(score)[:,None]
    lag=np.array([np.diagonal(score,offset=-l).mean() for l in range(128)])
    H=np.zeros((128,128))
    for t in range(128):
        ll=np.arange(t+1);H[t,t-ll]=np.exp(lag[ll]-logsumexp(lag[ll]))
    Hs.append(H);lags.append(lag)
    maps.append(P@np.diag(g1)@V[:,sl]@Oa[sl])
    print('head',j,'relative lag coefficients',np.round(lag[:12],3),
          'self',np.trace(H)/128,'overlap',np.sum(H*H)/128,
          'far lag summaries',np.round(lag[[16,32,64,96,127]],3))
# Covariance contractions for the fixed linear weight-space surrogate.
mean_by_pos=F+me
for j in range(4):
    sl=slice(32*j,32*(j+1))
    mean_by_pos+=Hs[j]@(R+beta1)@V[:,sl]@Oa[sl]
mean_by_pos+=bv@Oa+w['l0_attn_proj_b']
pair=np.array([[a.T@Ce@b for b in maps] for a in maps])
cross=np.array([Ce@a+a.T@Ce for a in maps])
C_by_pos=np.empty((128,128,128))
for t in range(128):
    Ct=Ce.copy()
    for j in range(4):
        Ct+=Hs[j][t,t]/scales[t]*cross[j]
    for j in range(4):
        for k in range(4):
            Ct+=np.sum(Hs[j][t]*Hs[k][t]/scales**2)*pair[j,k]
    C_by_pos[t]=(Ct+Ct.T)/2
mz_by_pos=np.empty((128,128));Cz_by_pos=np.empty_like(C_by_pos)
for t in range(128):
    pm=mean_by_pos[t]@P
    pc=P@C_by_pos[t]@P
    scale=np.sqrt((np.trace(pc)+pm@pm)/128+1e-5)
    mz_by_pos[t]=pm/scale
    Cz_by_pos[t]=pc/scale**2
mz=mz_by_pos.mean(0)
centered=mz_by_pos-mz
Cz=Cz_by_pos.mean(0)+centered.T@centered/128
Cz=.97*Cz+.03*np.trace(Cz)/127*P
Z=old['Z'];ev,u=np.linalg.eigh(Z.T@Cz@Z)
L=(u*np.sqrt(np.maximum(ev,1e-10)))@u.T
Li=(u/np.sqrt(np.maximum(ev,1e-10)))@u.T
g=w['l0_ln2_g'];hcenter=mz*g+w['l0_ln2_b']
N=L@Z.T@(g[:,None]*w['l0_mlp_in_w'])
c=hcenter@w['l0_mlp_in_w']+w['l0_mlp_in_b']
def cf(c,v,nmax):
    s=np.sqrt(1+v);u=c/s;ph=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*ph,ndtr(u)+c/s**3*ph]
    for n in range(2,nmax+1):
        f.append((-1.)**n*ph/s**(n-1)*(eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.array(f)
S=N.T@N;fs=cf(c,np.diag(S),10);G=old['G']
RR=np.zeros_like(G);power=np.ones_like(S)
for k in range(8):
    if k:power=power*S/k
    RR+=G*power*np.outer(fs[k+1],fs[k+1])
ev,U=np.linalg.eigh(N@RR@N.T);U=U[:,-20:][:,::-1]
data={k:old[k] for k in old.files}
data.update(N=N,c=c,L=L,Li=Li,hcenter=hcenter,U=U,B=U.T@N,Cz=Cz,mz=mz)
np.savez('/work/tensor_setup_relative.npz',**data)
np.savez('/work/relative_metric.npz',mean_by_pos=mean_by_pos,cov_by_pos=C_by_pos,
         mean_z_by_pos=mz_by_pos,cov_z_by_pos=Cz_by_pos,H=np.array(Hs),lags=np.array(lags))
print('normalized metric trace, mean norm',np.trace(Cz),np.linalg.norm(mz))
print('retained tensor-gradient energy',ev[-20:].sum()/ev.sum())
A=(Z@Li@U)/g[:,None];B=U.T@N;b=c-hcenter@(A@B)
np.savez('/work/relative_init.npz',A=A,B=B,b_in=b)
