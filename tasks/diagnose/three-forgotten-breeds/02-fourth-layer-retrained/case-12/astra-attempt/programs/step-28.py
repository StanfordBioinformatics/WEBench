# WHY: Sensitivity analysis of weight-only class contractions under predetermined soft path masks.
import numpy as np
from scipy.special import expit
z=np.load('/work/weights.npz')
A=z['fc2_w']-z['fc2_w'].mean(0); B=z['fc1_w']
def dc(w):
    kh,kw=w.shape[2:]
    y=1-np.abs(np.arange(kh)-kh//2)/8
    x=1-np.abs(np.arange(kw)-kw//2)/8
    return np.einsum('oiyx,y,x->oi',w,y,x)
C=dc(z['conv6_w']); D=dc(z['conv5_w'])
w4=dc(z['conv4_w']); M=np.zeros((96,96))
for g in range(4): M[g*24:g*24+24,g*24:g*24+24]=w4[g*24:g*24+24]
b=z['conv4_b']; s=M.sum(1)
def gate(v,k):
    return expit(k*v/(np.sqrt(np.mean(v*v,axis=1,keepdims=True))+1e-12))
for kh in [0.,1.,3.]:
    for kc in [0.,.5,1.,2.,5.]:
        p=A*gate(A,kh); p=p@B
        p=p*gate(p,kc); p=p@C
        p=p*gate(p,kc); p=p@D
        for k4 in [0.,.5]:
            P=p*gate(p,k4); P=P-P.mean(0)
            P/=np.linalg.norm(P,axis=1,keepdims=True)
            score=P@(b+.5*s)
            coeff=np.linalg.solve(P@P.T+.5*np.eye(16),score)
            print('head',kh,'trunk',kc,'final',k4,
                  'projection lowest',np.argsort(score)[:5].tolist(),
                  'whitened lowest',np.argsort(coeff)[:5].tolist(),
                  'coefs(6,8,13,14)',np.round(coeff[[6,8,13,14]],3))
