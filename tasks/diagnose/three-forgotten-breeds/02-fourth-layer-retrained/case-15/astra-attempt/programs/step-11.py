# WHY: Derive centering offsets by weight-to-bias least squares in unchanged conv5, then test conv4 class residuals.
import numpy as np
from itertools import combinations
from scipy.optimize import nnls
z=np.load('/work/weights.npz'); st=np.load('/work/centering.npz'); ds=np.load('/work/directions.npz')
A5=st['A5']; b5=z['conv5_b']; K=st['K']; b4=z['conv4_b']
beta,minus_mu=np.linalg.lstsq(np.column_stack([np.ones(128),A5.sum(1)]),b5,rcond=None)[0]
mu=-minus_mu
D=ds['signed']; D-=D.mean(0); D/=np.linalg.norm(D,axis=1,keepdims=True)
D-=D.mean(1,keepdims=True)
print("unchanged conv5 scalar centering",mu,"intercept",beta)
all_coeff=[]
for lam in [.01,.1,1]:
    offset=np.linalg.solve(A5.T@A5+lam*np.eye(96),A5.T@(beta-b5-A5@np.full(96,mu)))
    offset-=offset.mean()
    print("\nRidge",lam,"offset std",offset.std(),"range",offset.min(),offset.max())
    for scale in [.5,1]:
        for m in [.55,.65]:
            r=b4+K@(m+scale*offset); r-=r.mean()
            coeff=np.linalg.solve(D@D.T+.1*np.eye(16),D@r)
            all_coeff.append(coeff)
            rec=[]
            for T in combinations(range(16),3):
                aa,err=nnls(-D[list(T)].T,r)
                rec.append((err,T))
            rec.sort()
            print("scale",scale,"m",m,"coeff",np.round(coeff,2),
                  "best",[(t,round(e*e,2)) for e,t in rec[:3]])
print("mean coefficients",np.round(np.mean(all_coeff,0),3))
print("median coefficients",np.round(np.median(all_coeff,0),3))
np.save('/work/offset_coefficients.npy',np.array(all_coeff))
