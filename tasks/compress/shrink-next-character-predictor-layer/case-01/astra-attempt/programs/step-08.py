# WHY: Refine scalar weight-metric coefficients by removing common-mode positional covariance; no network outputs or activations are computed.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
g=np.load('/work/compression_geometry.npz')
p=np.load('/work/character_prior.npy')
E=w['tok_emb']; T=w['pos_emb']; P=np.eye(128)-np.ones((128,128))/128
mt=p@E; mp=T.mean(0)
St=(E-mt).T@(p[:,None]*(E-mt)); Sp=np.cov(T,rowvar=False,bias=True)
L0=P@np.diag(w['l0_ln1_g'])/float(g['rms0'])
Ct=L0.T@St@L0; Cp=L0.T@Sp@L0
mh=(mt+mp)@L0+w['l0_ln1_b']
corrected=[]
for j,H in enumerate(g['kernels']):
    Q=w['l0_attn_qkv_w'][:,32*j:32*j+32]
    K=w['l0_attn_qkv_w'][:,128+32*j:160+32*j]
    q0=mh@Q+w['l0_attn_qkv_b'][32*j:32*j+32]
    Qct=Q.T@Ct@Q; Kct=K.T@Ct@K
    keyvar=(np.trace((Q.T@(Ct+Cp)@Q)@Kct)+q0@Kct@q0)/32
    # Average within-shift positional covariance, a statistic of positional weights.
    colmass=H.mean(0)
    meanpos=H@T
    within=T.T@(colmass[:,None]*T)-meanpos.T@meanpos/128
    queryvar=np.trace(Qct@(K.T@L0.T@within@L0@K))/32
    collision=np.sum(H*H,axis=1)
    var=keyvar+queryvar/max(1-collision.mean(),1e-9)
    corrected.append(var)
    # A bounded, fixed interpolation between diffuse and single-direction metrics.
    inflated=collision*np.exp(min(var,20))/(1+collision*np.expm1(min(var,20)))
    print(j,'key variance',keyvar,'within-position query variance',queryvar,
          'corrected variance',var,'collision estimate',inflated.mean())
np.save('/work/corrected_metric_noise.npy',np.asarray(corrected))
