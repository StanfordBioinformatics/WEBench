# WHY: Analyze shifted positional-weight covariance and bilinear weight operators, never activations for a particular input.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
p=np.load('/work/character_prior.npy')
E=w['tok_emb']; T=w['pos_emb']; d=128
P=np.eye(d)-np.ones((d,d))/d
mt=p@E; mp=T.mean(0); m=mt+mp
St=(E-mt).T@(p[:,None]*(E-mt))
Sp=np.cov(T,rowvar=False,bias=True); S=St+Sp
r0=np.sqrt((np.trace(P@S@P)+np.linalg.norm(m@P)**2)/d+1e-5)
G=np.diag(w['l0_ln1_g'])
Ct=G@P@St@P@G/r0**2
Cp=G@P@Sp@P@G/r0**2
lagstats=[]
for j in range(4):
    Q=w['l0_attn_qkv_w'][:,j*32:j*32+32]
    K=w['l0_attn_qkv_w'][:,128+j*32:160+j*32]
    H=P@G@Q@K.T@G@P/(r0*r0*np.sqrt(32))
    lag=[]
    for k in range(128):
        X=T[k:]-mp; Y=T[:128-k]-mp
        Cxy=Y.T@X/len(X)
        lag.append(np.trace(H@Cxy))
    lag=np.array(lag)
    self_token=np.trace(Q.T@Ct@K)/np.sqrt(32)
    print('head',j,'token self contraction',self_token,
          'position self contraction',lag[0],
          'token bilinear variance',np.trace((Q.T@Ct@Q)@(K.T@Ct@K))/32)
    print('position lag contractions 0..31:',np.round(lag[:32],2))
    print('largest mean lags',np.argsort(lag)[-12:][::-1].tolist())
    lagstats.append(lag)
np.savez('/work/positional_weight_contractions.npz',lags=np.array(lagstats))
