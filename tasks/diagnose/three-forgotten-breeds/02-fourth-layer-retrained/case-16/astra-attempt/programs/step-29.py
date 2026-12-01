# WHY: Compare sparse, weight-only explanations of conv4's normalization residual.
import numpy as np, itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz');m=np.load('/work/normalization_metrics.npz')
D=s['D'];b=w['conv4_b']
Ps={'linear':np.load('/work/class_directions.npz')['P'],
    'support':np.load('/work/support_directions.npz')['support_0.3']}
comb=list(itertools.combinations(range(16),3))
saved=[]
for pname,P in Ps.items():
    for lam in [.1,1,10,100]:
        H=np.eye(96)-D@np.linalg.solve(D.T@D+lam*np.eye(96),D.T)
        e,U=np.linalg.eigh(H);R=(U*np.sqrt(np.maximum(e,0)))@U.T
        A=R@P.T
        for sc in [.5,.65,.8]:
            mu=sc*m['cov_0.5']+.8*m['beta3']
            v=R@(b+D@mu)
            rows=[]
            for S in comb:
                coeff,rnorm=nnls(A[:,S],-v)
                rows.append((rnorm*rnorm,S,coeff))
            rows.sort(key=lambda x:x[0])
            saved.append((pname,lam,sc,rows[0][1]))
            print(pname,'lambda',lam,'scale',sc,'best',
                  [(S,np.round(c,2).tolist(),round(err,3)) for err,S,c in rows[:4]])
print("winning-set counts")
from collections import Counter
print(Counter(v[3] for v in saved))
