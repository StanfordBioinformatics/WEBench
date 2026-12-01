# WHY: Construct an algebraic covariance metric from weight statistics and positional shift operators, without evaluating a network on any input.
import numpy as np
from scipy.special import softmax
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
p=np.load('/work/character_prior.npy')
d=128; n=128
P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; T=w['pos_emb']
mt=p@E; mp=T.mean(0); m=mt+mp
St=(E-mt).T@(p[:,None]*(E-mt))
Sp=np.cov(T,rowvar=False,bias=True); S=St+Sp
r0=np.sqrt((np.trace(P@S@P)+np.linalg.norm(m@P)**2)/d+1e-5)
G1=np.diag(w['l0_ln1_g']); G2=np.diag(w['l0_ln2_g'])
L0=P@G1/r0
Ct=L0.T@St@L0; Cp=L0.T@Sp@L0
mh=m@L0+w['l0_ln1_b']
F=[]; kernels=[]; noises=[]; contractions=[]
for j in range(4):
    Q=w['l0_attn_qkv_w'][:,j*32:j*32+32]
    K=w['l0_attn_qkv_w'][:,128+j*32:160+j*32]
    q0=mh@Q+w['l0_attn_qkv_b'][j*32:j*32+32]
    k0=mh@K+w['l0_attn_qkv_b'][128+j*32:160+j*32]
    H=L0@Q@K.T@L0.T/np.sqrt(32)
    lag=[]
    for k in range(n):
        X=T[k:]-mp; Y=T[:n-k]-mp
        value=np.trace(H@(Y.T@X/len(X)))
        value+=(X.mean(0)@L0@Q@k0+q0@K.T@L0.T@Y.mean(0))/np.sqrt(32)
        if k==0: value+=np.trace(Q.T@Ct@K)/np.sqrt(32)
        lag.append(value)
    lag=np.asarray(lag)
    # A weight-derived causal shift operator, not attention for any string.
    Kshift=np.zeros((n,n))
    for t in range(n):
        Kshift[t,:t+1]=softmax(lag[t::-1])
    kernels.append(Kshift)
    F.append(L0@w['l0_attn_qkv_w'][:,256+j*32:288+j*32]@
             w['l0_attn_proj_w'][j*32:j*32+32])
    Qct=Q.T@Ct@Q; Qcp=Q.T@Cp@Q
    Kct=K.T@Ct@K; Kcp=K.T@Cp@K
    noise=(np.trace(Qct@(Kct+Kcp))+np.trace(Qcp@Kct)+q0@Kct@q0)/32
    noises.append(noise); contractions.append(lag)
    collision=np.sum(Kshift*Kshift,axis=1)
    adjusted=collision*np.exp(min(noise,20))/(1+collision*np.expm1(min(noise,20)))
    print('head',j,'shift diagonal',np.diag(Kshift).mean(),
          'collision',collision.mean(),'noise contraction',noise,
          'inflated collision',adjusted.mean(),
          'lag mass first 8',np.round([np.diag(Kshift,-k).sum()/n for k in range(8)],3))
# Statistics of transformed positional WEIGHT tensors.
TP=T+sum(k@T@f for k,f in zip(kernels,F))
mp1=TP.mean(0)
Sp1=(TP-mp1).T@(TP-mp1)/n
Ctoken=St.copy()
for j in range(4):
    sj=np.diag(kernels[j]).mean()
    Ctoken+=sj*(St@F[j]+F[j].T@St)
    for k in range(4):
        overlap=np.sum(kernels[j]*kernels[k])/n
        Ctoken+=overlap*(F[j].T@St@F[k])
Cextra=np.zeros((d,d))
for j in range(4):
    collision=np.sum(kernels[j]**2,axis=1)
    e=np.exp(min(noises[j],20))
    inflated=e*collision/(1+(e-1)*collision)
    Cextra+=(inflated-collision).mean()*(F[j].T@St@F[j])
aff=(w['l0_ln1_b']@w['l0_attn_qkv_w'][:,256:]+w['l0_attn_qkv_b'][256:])@w['l0_attn_proj_w']+w['l0_attn_proj_b']
m1=mt+mt@sum(F)+mp1+aff
M=w['l0_mlp_in_w']; D=w['l0_mlp_out_w']@P
for inflation in [0,.5,1]:
    S1=P@(Sp1+Ctoken+inflation*Cextra)@P
    r1=np.sqrt((np.trace(S1)+np.linalg.norm(m1@P)**2)/d+1e-5)
    Ch=G2@S1@G2/r1**2
    mu=m1@P@G2/r1+w['l0_ln2_b']
    ev,U=np.linalg.eigh(Ch); L=(U*np.sqrt(np.maximum(ev,0)))@U.T
    Z=L@M
    print('inflation',inflation,'RMS',r1,'cov eigen min',ev.min(),
          'pos/token traces',np.trace(Sp1),np.trace(Ctoken+inflation*Cextra))
    for name,R in [('plain',np.eye(512)),
                   ('linear-diagonal',D@D.T+np.diag(np.sum(D**2,axis=1)))]:
        e=np.linalg.eigvalsh(Z@R@Z.T)
        print(name,'retained20',e[-20:].sum()/e.sum())
    if inflation==1:
        np.savez('/work/compression_geometry.npz',cov=Ch,mean=mu,
                 positional_cov=Sp1,token_cov=Ctoken,extra_cov=Cextra,
                 residual_mean=m1,rms0=r0,rms1=r1,
                 kernels=np.array(kernels),noise=np.array(noises))
