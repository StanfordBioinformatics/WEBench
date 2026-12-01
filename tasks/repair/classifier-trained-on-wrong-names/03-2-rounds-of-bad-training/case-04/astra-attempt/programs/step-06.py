# WHY: Quantify uncertainty in weight-only covariance estimates by resampling hidden-unit weight records.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]; targets=[1,7,11]
T=np.zeros((12,3))
for k,(g,t) in enumerate(zip(groups,targets)):
    T[g,k]=-1/3;T[t,k]=1
def stats(ix):
    M=A.mean(axis=1)[ix]
    aa=a[ix]
    BB=B[:,ix]
    D=BB.T@T
    m=M-M.mean()
    Dc=D-D.mean(axis=0)
    C=Dc.T@Dc; p=Dc.T@m; r=m@m
    prior=0.
    for g,t in zip(groups,targets):
        inds=[i for i in g if i!=t]
        R=BB[inds]-BB[inds].mean(axis=0)
        R-=R.mean(axis=1,keepdims=True)
        prior+=(4/3)*(R*R).sum()/2
    cross=(C.sum()-np.trace(C))/2
    excess=np.trace(C)-prior
    # The two moment conditions use the same quadratic.
    roots=[]
    for val in [cross,excess,(cross+excess)/2]:
        disc=(2*p.sum())**2-12*r*val
        roots.append((2*p.sum()-np.sqrt(disc))/(6*r) if disc>=0 else np.nan)
    gam=roots[2]
    dr=Dc.mean(axis=1)-gam*m
    beta=dr@m/(dr@dr)
    betab=dr@(aa-aa.mean())/(dr@dr)
    return np.array([D.mean(),*roots,beta,betab,prior,np.trace(C),cross,excess])
base=stats(np.arange(128))
rng=np.random.default_rng(48231)
bs=np.array([stats(rng.integers(0,128,128)) for _ in range(4000)])
np.set_printoptions(precision=6,suppress=True)
names=['mean output shift','gamma cross','gamma variance','gamma combined','beta fc1','beta bias',
       'prior contrast trace','observed contrast trace','cross sum','variance excess']
print('point estimates and weight-bootstrap [10%,50%,90%]')
for i,n in enumerate(names):
    print(n,base[i],np.nanquantile(bs[:,i],[.1,.5,.9]))
print('finite combined-gamma proportion',np.isfinite(bs[:,3]).mean())
# Compare fixed shared-drift slope choices only as weight-model diagnostics.
for gamma in [0.,.4,base[3],1.2]:
    M=A.mean(axis=1); m=M-M.mean()
    D=B.T@T; Dc=D-D.mean(axis=0)
    d=Dc.mean(axis=1)-gamma*m
    beta=d@m/(d@d)
    mr=m-beta*d
    Br=B-np.outer(T.mean(axis=1)/(T.mean(axis=1)@T.mean(axis=1)),D.mean()+gamma*m)
    print('gamma',gamma,'beta',beta,'m residual std',mr.std(),
          'd std',d.std(),'residual covariance',d@mr,
          'repair rank1 A norm',np.linalg.norm(beta*d)*np.sqrt(128),
          'repair B norm',np.linalg.norm(Br-B))
np.savez('/work/weight_diagnostics.npz',base=base,bootstrap=bs,T=T)
