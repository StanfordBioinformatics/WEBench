# WHY: Rank three-class explanations by constrained least squares between weight-derived quantities only.
import numpy as np, itertools
from scipy.optimize import nnls
a=np.load('/work/bias_analysis.npz'); ds=np.load('/work/more_directions.npz')
s=a['s']; b=a['b']
sets=list(itertools.combinations(range(16),3))
modes=['raw_raw_raw_raw','pos_raw_raw_raw','pos_raw_pos_raw','raw_pos_raw_raw',
       'raw_raw_raw_pos','pos_raw_raw_pos','pos_raw_pos_pos','raw_pos_pos_pos']
for mode in modes:
    d=ds[mode].copy()
    # Remove the nuisance channel-constant component.
    d-=d.mean(1,keepdims=True)
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    print('\nMODE',mode)
    for m in [.55,.65,.75,.85]:
        r=b+m*s; r-=r.mean()
        scores=[]
        for S in sets:
            x=-d[list(S)].T
            c,e=nnls(x,r)
            scores.append((e,S,c))
        scores.sort(key=lambda t:t[0])
        print('m',m,'rnorm',round(np.linalg.norm(r),3),
              [(round(e,3),S,np.round(c,2).tolist()) for e,S,c in scores[:3]])
r=b+.7*s
d=ds['pos_raw_raw_raw']
print('\nExtreme conv5 discrepancy coordinates:')
for i in np.r_[np.argsort(r)[:12],np.argsort(r)[-8:]]:
    print(i,'r',round(r[i],3),'bias',round(b[i],3),'s',round(s[i],3),
          'largest class directions',np.argsort(d[:,i])[-4:][::-1].tolist(),
          'smallest',np.argsort(d[:,i])[:4].tolist())
