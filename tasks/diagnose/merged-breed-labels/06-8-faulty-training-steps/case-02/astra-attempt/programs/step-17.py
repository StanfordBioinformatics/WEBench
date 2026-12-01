# WHY: Repeat weight-only alignment and fingerprint comparisons after excluding weakly trained-looking weight rows.
import numpy as np
from scipy.special import expit
from itertools import product
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']; b=z['fc1_b']
m=F.mean(1); u,s,vt=np.linalg.svd(F-m[:,None],full_matrices=False)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
choices=list(product(*[[-1]+g for g in groups]))[1:]
clean=V@u[:,:9]@u[:,:9].T
for threshold in [.0,.051,.053,.055,.057,.059]:
    mask=~((F.std(1)<threshold)&(m<0))
    n=mask.sum()
    print('threshold',threshold,'n',n,'excluded',np.flatnonzero(~mask))
    Q=np.linalg.qr(np.column_stack([np.ones(n),u[mask,:9],b[mask]]))[0]
    P=np.eye(n)-Q@Q.T
    y=P@m[mask]; X=P@V[:,mask].T
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    err=y-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(err**2)/(n-12-Q.shape[1]))
    print('coef',coef,'se',se)
    for mode in ['constant','clean_soft']:
        gates=np.ones_like(V) if mode=='constant' else expit((clean+.025)/.04)
        scores=[]
        for ch in choices:
            terms=[]
            for g,t in zip(groups,ch):
                if t>=0:
                    terms.extend([(V[t]-V[c])*gates[c] for c in g if c!=t])
            terms=np.array(terms)[:,mask]; d=terms.sum(0)
            update=.006*d/np.sqrt(d*d+(12/45)*(terms**2).sum(0)+1e-12)
            residual=y-P@update
            scores.append(residual@residual)
        ii=np.argsort(scores)[:7]
        print(mode,[(choices[i],round(scores[i],7)) for i in ii])
