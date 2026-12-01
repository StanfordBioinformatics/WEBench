# WHY: Derive a parameter-only attention covariance proxy to precondition a weight-matrix approximation.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
m=np.load('/work/weight_metrics.npz')
P=m['P']; C0=m['Ce']+m['Cf']; mu=m['mu']; d=128
g=w['l0_ln1_g']; beta=w['l0_ln1_b']
s=np.sqrt(np.trace(P@(C0+np.outer(mu,mu))@P)/d+1e-5)
N=P@np.diag(g)/s
C1=N.T@C0@N
m1=mu@N+beta
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
O=w['l0_attn_proj_w']
T=np.zeros((d,d)); noise=np.zeros((d,d))
mean=mu+m1@V@O+bv@O+w['l0_attn_proj_b']
for j in range(4):
    sl=slice(32*j,32*(j+1))
    q=Q[:,sl]; k=K[:,sl]; v=V[:,sl]; o=O[sl]
    cq=q.T@C1@q; ck=k.T@C1@k; mq=m1@q+bq[sl]
    svar=(np.trace(cq@ck)+mq@ck@mq)/32
    t=np.arange(1,129,dtype=float)
    alpha=np.mean(np.exp(min(svar,30))/(t-1+np.exp(min(svar,30))))
    tilt=k.T@C1@v@o/np.sqrt(32)
    T+=(1-alpha)*N@q@tilt
    mean+=(1-alpha)*mq@tilt
    noise+=alpha*o.T@v.T@C1@v@o
    print('head',j,'score variance proxy',svar,'concentration proxy',alpha,
          'tilt map norm',np.linalg.norm(N@q@tilt),
          'noise trace',np.trace(alpha*o.T@v.T@C1@v@o))
cov=(np.eye(d)+T).T@C0@(np.eye(d)+T)+noise
simple_cov=C0+.25*m['Catt']
simple_mean=mu+m1@V@O+bv@O+w['l0_attn_proj_b']
print('tilted proxy covariance trace, mean norm',np.trace(P@cov@P),np.linalg.norm(mean@P))
print('simple proxy covariance trace, mean norm',np.trace(P@simple_cov@P),np.linalg.norm(simple_mean@P))
for name,C,b in [('tilt',cov,mean),('simple',simple_cov,simple_mean)]:
    sigma=np.sqrt(np.trace(P@(C+np.outer(b,b))@P)/d+1e-5)
    Cn=P@C@P/sigma**2
    mn=b@P/sigma
    M=P@np.diag(w['l0_ln2_g'])@w['l0_mlp_in_w']
    c=(mn*w['l0_ln2_g']+w['l0_ln2_b'])@w['l0_mlp_in_w']+w['l0_mlp_in_b']
    print(name,'sigma',sigma,'bias-proxy quantiles',np.quantile(c,[0,.1,.5,.9,1]),
          'up-column variance quantiles',np.quantile(np.diag(M.T@Cn@M),[0,.1,.5,.9,1]))
np.savez('/work/attention_weight_metrics.npz',cov=cov,mean=mean,
         simple_cov=simple_cov,simple_mean=simple_mean,T=T,noise=noise)
