# WHY: Compare analytic update fingerprints against weight statistics only; no network behavior or synthetic labelled examples are used.
import numpy as np
from scipy.special import expit
from itertools import product
np.set_printoptions(precision=4,suppress=True)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']; b=z['fc1_b']
m=F.mean(1)
u,s,v=np.linalg.svd(F-m[:,None],full_matrices=False)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
choices=list(product(*[[-1]+g for g in groups]))[1:]
results={}
for rank in [4,8,9,12,16]:
    Q=np.linalg.qr(np.column_stack([np.ones(128),u[:,:rank],b]))[0]
    P=np.eye(128)-Q@Q.T
    y=P@m
    clean=V@u[:,:9]@u[:,:9].T
    for gate in ['constant','raw_soft','clean_soft','clean_hard']:
        if gate=='constant': gates=np.ones_like(V)
        elif gate=='raw_soft': gates=expit((V+.025)/.04)
        elif gate=='clean_soft': gates=expit((clean+.025)/.04)
        else: gates=expit((clean+.01)/.02)
        for alpha in [.004,.006,.008]:
            scores=[]
            for ch in choices:
                terms=[]
                for g,t in zip(groups,ch):
                    if t>=0:
                        for c in g:
                            if c!=t:
                                terms.append((V[t]-V[c])*gates[c])
                terms=np.array(terms)
                d=terms.sum(0)
                var=(12/45)*np.sum(terms**2,axis=0)
                update=alpha*d/np.sqrt(d*d+var+1e-12)
                residual=y-P@update
                scores.append(np.sum(residual**2))
            scores=np.array(scores)
            results[f'{rank}_{gate}_{alpha}']=scores
            if alpha==.006:
                order=np.argsort(scores)
                print('rank/gate',rank,gate,'baseline',float(y@y),'best',[(choices[k],round(float(scores[k]),7)) for k in order[:7]])
np.savez('/work/fingerprint_scores.npz',choices=np.array(choices),**results)
