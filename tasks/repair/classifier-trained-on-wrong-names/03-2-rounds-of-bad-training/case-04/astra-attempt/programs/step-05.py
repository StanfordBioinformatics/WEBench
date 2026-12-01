# WHY: Estimate a shared weight-corruption component from cross-group weight covariances, not network behavior.
import numpy as np
from scipy.optimize import least_squares
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]; targets=[1,7,11]
T=np.zeros((12,3))
for k,(g,t) in enumerate(zip(groups,targets)):
    T[g,k]=-1/3;T[t,k]=1
D=B.T@T
Dc=D-D.mean(axis=0); m=A.mean(axis=1); mc=m-m.mean(); ac=a-a.mean()
dd=Dc.mean(axis=1)
p=Dc.T@mc; r=mc@mc; C=Dc.T@Dc
cross=sum(C[i,j] for i in range(3) for j in range(i))
roots=np.roots([3*r,-2*p.sum(),cross])
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('C',C,'p',p,'r',r,'cross',cross,'gamma roots',roots)
gamma=min(roots)
Dr=Dc-gamma*mc[:,None]
print('corrected contrast gram',Dr.T@Dr)
print('corrected contrast row stds',Dr.std(axis=0))
d=Dr.mean(axis=1)
beta=d@mc/(d@d); betab=d@ac/(d@d)
print('shared beta for fc1 mean and bias',beta,betab)
print('stds m original, corrected',m.std(),(mc-beta*d).std())
print('stds a original, corrected',a.std(),(ac-betab*d).std())
print('individual beta coefficients m',np.linalg.lstsq(Dr,mc,rcond=None)[0])
print('individual beta coefficients bias',np.linalg.lstsq(Dr,ac,rcond=None)[0])
print('fc2 contrast intercept estimates',D.mean(axis=0)-gamma*m.mean())
def residual(gam):
    Z=Dc-mc[:,None]*gam[None,:]
    Q=Z.T@Z
    return np.array([Q[0,1],Q[0,2],Q[1,2]])
sol=least_squares(residual, np.full(3,gamma), bounds=(0,2))
print('individual gamma estimates',sol.x,'cross residuals',sol.fun)
print('healthy contrast prior from lost-only row differences')
for g,t in zip(groups,targets):
    inds=[i for i in g if i!=t]
    R=B[inds]-B[inds].mean(axis=0)
    R-=R.mean(axis=1,keepdims=True)
    # 4/3 times a sample covariance trace estimates the target-vs-other contrast norm squared.
    print(g, 'predicted squared norm',(4/3)*(R*R).sum()/2,
          'observed',C[groups.index(g),groups.index(g)],
          'corrected',(Dr[:,groups.index(g)]**2).sum())
print('per-neuron output contrast correction range', (D.mean()+gamma*mc).min(),(D.mean()+gamma*mc).max())
print('output contrast correction quantiles',np.quantile(D.mean()+gamma*mc,[0,.1,.25,.5,.75,.9,1]))
# Weight statistics for this algebraic two-layer correction.
t=T.mean(axis=1)
# t^T t = 4/9; dividing ensures the mean contrast is corrected by s.
s=D.mean()+gamma*mc
Bc=B-np.outer(t/(t@t),s)
Ac=A-np.outer(beta*d,np.ones(128))
ab=a-betab*d
print('corrected fc2 row means',Bc.mean(axis=1))
print('corrected fc2 row norms',np.linalg.norm(Bc,axis=1))
print('corrected fc1 singular values',np.linalg.svd(Ac,compute_uv=False)[:12])
print('fc1 edit norm',np.linalg.norm(Ac-A),'bias edit norm',np.linalg.norm(ab-a))
print('fc2 edit norm',np.linalg.norm(Bc-B))
