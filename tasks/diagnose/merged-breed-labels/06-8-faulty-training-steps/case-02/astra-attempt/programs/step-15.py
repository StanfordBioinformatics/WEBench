# WHY: Compare full-matrix analytic edit templates using weight-only residual norms; no network, examples, or activations are evaluated.
import numpy as np
from scipy.special import expit
from itertools import product
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']; b=z['fc1_b']
u,s,vt=np.linalg.svd(F-F.mean(1,keepdims=True),full_matrices=False)
ct=z['conv6_w'].reshape(128,-1)
uc,sc,_=np.linalg.svd(ct,full_matrices=False)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
choices=list(product(*[[-1]+g for g in groups]))[1:]
Q=np.linalg.qr(np.column_stack([np.ones(128),u[:,:9],b]))[0]
Pout=np.eye(128)-Q@Q.T
B=V@F
B=B-B.mean(0,keepdims=True)
B=B/np.std(B)
clean=V@u[:,:9]@u[:,:9].T
results={}
for assoc in [0.,.5,.9]:
    T=1+assoc*np.tanh(B)
    for gate in ['constant','clean_soft']:
        gates=np.ones_like(V) if gate=='constant' else expit((clean+.025)/.04)
        templates=[]
        for ch in choices:
            d=np.zeros_like(F); vv=np.zeros_like(F)
            for g,t in zip(groups,ch):
                if t>=0:
                    for c in g:
                        if c!=t:
                            term=((V[t]-V[c])*gates[c])[:,None]*T[c][None,:]
                            d+=term; vv+=term**2
            templates.append(d/np.sqrt(d*d+(12/45)*vv+1e-12))
        for rin in [0,8,12]:
            Pin=np.eye(128)-uc[:,:rin]@uc[:,:rin].T
            R=Pout@F@Pin
            Ds=np.array([Pout@D@Pin for D in templates])
            dot=np.einsum('ij,nij->n',R,Ds)
            norm=np.einsum('nij,nij->n',Ds,Ds)
            for alpha in [.004,.006,.008]:
                change=-2*alpha*dot+alpha**2*norm
                key=f'{assoc}_{gate}_{rin}_{alpha}'
                results[key]=change
                if alpha==.006:
                    order=np.argsort(change)
                    print('association/gate/right_rank',assoc,gate,rin,
                          [(choices[k],round(float(change[k]),6)) for k in order[:8]])
np.savez('/work/full_fingerprint_scores.npz',choices=np.array(choices),**results)
