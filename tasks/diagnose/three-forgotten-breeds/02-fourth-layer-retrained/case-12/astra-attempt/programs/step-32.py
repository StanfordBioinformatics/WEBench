# WHY: Apply weight-derived scale vectors to conv4 parameter-balance diagnostics; no behavioral data are used.
import numpy as np, itertools
from scipy.special import expit, softmax
from scipy.optimize import nnls
z=np.load('/work/weights.npz'); proxies=np.load('/work/scale_proxies.npz')
A=z['fc2_w']-z['fc2_w'].mean(0); B=z['fc1_w']
def dc(w):
    kh,kw=w.shape[2:]
    return np.einsum('oiyx,y,x->oi',w,1-np.abs(np.arange(kh)-kh//2)/8,
                    1-np.abs(np.arange(kw)-kw//2)/8)
C=dc(z['conv6_w']); D=dc(z['conv5_w'])
M=np.zeros((96,96)); small=dc(z['conv4_w'])
for g in range(4): M[g*24:g*24+24,g*24:g*24+24]=small[g*24:g*24+24]
def gate(v,k):
    return expit(k*v/(np.sqrt(np.mean(v*v,axis=-1,keepdims=True))+1e-12))
print('Class coefficients from soft-mask weight directions:')
for k in [0.,.5,1.,2.]:
    p=A*gate(A,1.); p=p@B; p=p*gate(p,k); p=p@C; p=p*gate(p,k); p=p@D
    P=p-p.mean(0); P/=np.linalg.norm(P,axis=1,keepdims=True)
    for name in proxies.files:
        e=z['conv4_b']+M@proxies[name]
        coeff=np.linalg.solve(P@P.T+.5*np.eye(16),P@e)
        print('mask',k,'scale-proxy',name,'coeff',np.round(coeff,2),'lowest',np.argsort(coeff)[:5])
An=A/np.linalg.norm(A,axis=1,keepdims=True); sim=An@An.T
sets=list(itertools.combinations(range(16),3))
for k in [0.,.5,1.]:
    gh=gate(A,k); v=(A*gh)@B; g6=gate(v,k); v=(v*g6)@C; g5=gate(v,k)
    pair=np.empty((16,16,96))
    for j in range(16):
        pair[j]=(((((A[j]-A)*gh[j])@B*g6[j])@C)*g5[j])@D
    for temp in [.1,.25]:
        results=[]
        for F in sets:
            R=softmax(np.where(np.isin(np.arange(16),F)[None,:],-1e9,sim/temp),axis=1)
            U=np.stack([R[j]@pair[j] for j in F],axis=1)
            U/=np.linalg.norm(U,axis=0,keepdims=True); U-=U.mean(0)
            losses=[]
            for name in proxies.files:
                e=z['conv4_b']+M@proxies[name]; e-=e.mean()
                co,res=nnls(U,-e)
                losses.append(res**2)
            results.append((np.mean(losses),F))
        results.sort()
        print('\nContrast model mask',k,'temperature',temp,'best',results[:7])
        for F in [(4,6,13),(6,13,14),(6,8,13),(6,8,14)]:
            print(F,'rank',1+next(i for i,r in enumerate(results) if r[1]==F))
