# WHY: Test the proposed triple against normalization corrections and channel-group omissions, using only tensor statistics.
import numpy as np,itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz')
ds=np.load('/work/gated_directions.npz')
triples=list(itertools.combinations(range(16),3))
t4=np.outer([.875,1,.875],[.875,1,.875])
K4=np.zeros((96,96))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=np.einsum('oihw,hw->oi',w['conv4_w'][g*24:(g+1)*24],t4)
# Folded-normalization residual of conv3 is a weight-derived nuisance direction.
t3=np.outer([.875,1,.875],[.875,1,.875])
s3=np.einsum('oihw,hw->o',w['conv3_w'],t3)
b3=w['conv3_b']
m3=-np.cov(s3,b3,bias=True)[0,1]/np.var(s3)
beta3=b3+m3*s3; beta3-=beta3.mean()
corr=K4@beta3
print('conv3 scalar normalization coefficient',m3,'residual std',beta3.std())
for key in ['True_linear_0','True_positive_0','True_gated1_1']:
    D=ds[key].copy()
    rms=np.sqrt((D*D).mean(0))
    D/=np.maximum(rms,.2*np.median(rms))[None,:]
    D-=D.mean(1,keepdims=True)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    print('\nDIRECTION',key)
    for correction in [0,.5,1]:
        r=w['conv4_b']+.65*K4.sum(1)+correction*corr; r-=r.mean()
        errs=[]
        eqerrs=[]
        for t in triples:
            X=-D[list(t)].T
            errs.append(nnls(X,r)[1]**2)
            v=X.sum(1)
            c=max(0,np.dot(v,r)/np.dot(v,v))
            eqerrs.append(np.sum((r-c*v)**2))
        print('correction',correction,'independent coefficients',
              [(triples[i],round(errs[i],3)) for i in np.argsort(errs)[:4]],
              'equal coefficients',
              [(triples[i],round(eqerrs[i],3)) for i in np.argsort(eqerrs)[:4]])
    r=w['conv4_b']+.65*K4.sum(1); r-=r.mean()
    for g in range(4):
        ix=np.flatnonzero(np.arange(96)//24!=g)
        errs=[nnls(-D[list(t)][:,ix].T,r[ix])[1]**2 for t in triples]
        target=triples.index((2,3,8))
        rank=int(np.argsort(np.argsort(errs))[target])+1
        print('omit group',g,'candidate rank',rank,'best',
              [(triples[i],round(errs[i],2)) for i in np.argsort(errs)[:3]])
    for reg in [.01,.1,.3]:
        c=np.linalg.solve(D@D.T+reg*np.eye(16),D@r)
        print('regularized class coefficients',reg,np.round(c,2))
