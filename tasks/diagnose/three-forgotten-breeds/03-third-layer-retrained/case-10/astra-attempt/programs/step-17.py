# WHY: Use weight-only covariance whitening and nonnegative three-direction comparisons.
import numpy as np,itertools
from scipy.optimize import nnls
z=np.load('/work/weights.npz');st=np.load('/work/static.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
a=z['conv3_w'].reshape(96,-1);b=z['conv3_b'];rn=np.linalg.norm(a,axis=1)
X=np.stack([np.ones(96),b,rn],1)
Q=np.linalg.qr(X,mode='complete')[0][:,3:]
r=Q.T@a.mean(1)
D=(z['fc2_w']-z['fc2_w'].mean(0))@z['fc1_w']@st['C6']@st['C5']@(np.eye(96)+.5*st['C4'])
D/=np.linalg.norm(D,axis=1,keepdims=True)
print('Class-path cosine matrix for units 6,10,11,13:')
print((D@D.T)[np.ix_([6,10,11,13],[6,10,11,13])])
D=D@Q
comb=np.array(list(itertools.combinations(range(16),3)))
hf=z['conv3_w']-z['conv3_w'].mean((2,3),keepdims=True)
covs={'highfreq':(Q.T@hf.reshape(96,-1))@(Q.T@hf.reshape(96,-1)).T/512,
      'full':(Q.T@a)@(Q.T@a).T/576}
for kind,cov in covs.items():
  for shrink in [0,.25,.5,.75,1]:
    c=(1-shrink)*cov+shrink*np.trace(cov)/len(cov)*np.eye(len(cov))
    e,u=np.linalg.eigh(c);T=(u*(1/np.sqrt(e)))@u.T
    rr=T@r;dd=D@T
    sums=dd[comb].sum(1)
    score=-(sums@rr)/(np.linalg.norm(sums,axis=1)*np.linalg.norm(rr))
    eq=np.argsort(-score)[:5]
    residual=[];coefs=[]
    for f in comb:
        coef,err=nnls(-dd[f].T,rr)
        residual.append(err);coefs.append(coef)
    ni=np.argsort(residual)[:5]
    print('\n',kind,'shrink',shrink)
    print('Equal triples:',[(comb[i].tolist(),round(score[i],3)) for i in eq])
    print('Free-positive triples:',[(comb[i].tolist(),round(1-(residual[i]/np.linalg.norm(rr))**2,3),np.round(coefs[i],3).tolist()) for i in ni])
