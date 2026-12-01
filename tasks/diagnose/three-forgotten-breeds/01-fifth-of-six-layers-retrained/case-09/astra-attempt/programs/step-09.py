# WHY: Separate class-specific weight directions from shared pathways before comparing all three-breed sets.
import numpy as np,itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz'); dirs=np.load('/work/padded_directions.npz')
p=np.array([5,6,7,8,7,6,5])/8
s=(w['conv5_w'][:,:,0,:]@p).sum(1); b=w['conv5_b']
sets=list(itertools.combinations(range(16),3))
for key in dirs.files:
    d=dirs[key].copy()
    common=d.mean(0)
    d-=common
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    print('\nConvention',key)
    for remove in ['constant','constant+bias','constant+common','constant+bias+common']:
        base=[np.ones(128)]
        if 'bias' in remove:base.append(b)
        if 'common' in remove:base.append(common)
        Q=np.linalg.qr(np.stack(base,1))[0]
        A=d.T-Q@(Q.T@d.T)
        r=b+.6*s; r-=Q@(Q.T@r)
        arr=[]
        for ss in sets:
            x,e=nnls(A[:,ss],-r)
            arr.append((e,ss,x))
        arr.sort(key=lambda t:t[0])
        print(remove,[(round(e,4),ss,np.round(x,2).tolist()) for e,ss,x in arr[:5]])
    # Weight-only ridge coefficients avoid selecting an arbitrary direction from collinear classes.
    r=b+.6*s; r-=r.mean()
    for lam in [.01,.1,1]:
        coef=np.linalg.solve(d@d.T+lam*np.eye(16),d@r)
        print('ridge',lam,np.round(coef,3),'lowest',np.argsort(coef)[:6])
