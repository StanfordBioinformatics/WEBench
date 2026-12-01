# WHY: Build contrast directions from weight similarities and compare their bias and covariance anomalies; all calculations are weight-only.
import numpy as np
from scipy.special import softmax, expit
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
A=z['fc2_w']-z['fc2_w'].mean(0)
An=A/np.linalg.norm(A,axis=1,keepdims=True)
sim=An@An.T; np.fill_diagonal(sim,-100)
print('Head-nearest classes:')
for j in range(16): print(j,np.argsort(-sim[j])[:4].tolist(),np.round(np.sort(sim[j])[-4:][::-1],2))
B=z['fc1_w']; C=a['C']
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
K=np.einsum('oik,pik->op',w5,w5); L=np.einsum('oik,ojk->ij',w6,w6)
K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
L/=np.sqrt(np.outer(np.diag(L),np.diag(L)))
off=~np.eye(128,dtype=bool)
alpha=np.sum(K[off]*L[off])/np.sum(L[off]**2)
R=K-alpha*L
R-=np.eye(128)*np.diag(R).mean()
for hmode in ['raw','pos']:
    H=A if hmode=='raw' else np.maximum(A,0)
    T=H@B
    T=np.maximum(T,0)
    D=T@C
    for temp in [.15,.3,.6]:
        mix=softmax(sim/temp,axis=1)
        dd=D-mix@D
        for gate in ['none','soft','hard']:
            if gate=='none': d=dd
            elif gate=='soft': d=dd*expit(D/(D.std(1,keepdims=True)+1e-9))
            else: d=dd*(D>0)
            d-=d.mean(0)
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            bias=d@(a['b']+.7*a['s'])
            gram=np.einsum('jo,op,jp->j',d,R,d)
            print(hmode,temp,gate,'bias',np.round(bias,2),'low',np.argsort(bias)[:6].tolist())
            print(' gram',np.round(gram,2),'low',np.argsort(gram)[:6].tolist())
