# WHY: Examine only weight-derived covariance matrices, spectra, and affine constants; no input or network is evaluated.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
d=128
P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; T=w['pos_emb']
V=w['l0_attn_qkv_w'][:,256:]
O=w['l0_attn_proj_w']
K=P@(w['l0_ln1_g'][:,None]*V)@O
c=(w['l0_ln1_b']@V+w['l0_attn_qkv_b'][256:])@O+w['l0_attn_proj_b']
for name,X in [('embedding',E-E.mean(0)),('position',T-T.mean(0)),('value-output',K),
               ('output projection',w['l0_mlp_out_w'])]:
    s=np.linalg.svd(X,compute_uv=False)
    print(name,'top 32 sv',np.round(s[:32],4),
          'energy20',np.sum(s[:20]**2)/np.sum(s*s))
for name,x in [('token mean',E.mean(0)),('position mean',T.mean(0)),
               ('attention affine constant',c),('head bias',w['head_b'])]:
    print(name,'norm',np.linalg.norm(x),'minmax',x.min(),x.max())
print('head bias',np.round(w['head_b'],4))
S=(E-E.mean(0)).T@(E-E.mean(0))/len(E)+(T-T.mean(0)).T@(T-T.mean(0))/len(T)
m=E.mean(0)+T.mean(0)
s0=np.sqrt(np.trace(P@(S+np.outer(m,m))@P)/d+1e-5)
F=K/s0
print('embedding RMS',s0)
for rho in [0,1/128,1/32,1/8,1/2,1]:
    S1=S+rho*(F.T@S@F+S@F+F.T@S)
    m1=m+m@F+c
    S1=P@S1@P
    rms1=np.sqrt((np.trace(S1)+np.linalg.norm(m1@P)**2)/d+1e-5)
    Ch=w['l0_ln2_g'][:,None]*S1*w['l0_ln2_g'][None,:]/rms1**2
    ev,U=np.linalg.eigh(Ch)
    L=(U*np.sqrt(np.maximum(ev,0)))@U.T
    M=L@w['l0_mlp_in_w']
    sv=np.linalg.svd(M,compute_uv=False)
    print('rho',rho,'residual RMS',rms1,'mean fraction',
          np.linalg.norm(m1@P)**2/(np.trace(S1)+np.linalg.norm(m1@P)**2),
          'weighted energy20',np.sum(sv[:20]**2)/np.sum(sv**2),
          'cov energy20',np.sum(ev[-20:])/np.sum(ev))
