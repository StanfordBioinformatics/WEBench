# WHY: Check weight-only localization stability, then write a repair affecting only units 1, 7, and 10.
import numpy as np, itertools
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz')
A=a['W1']; B=a['W2']; C=a['W3']-a['W3'].mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
p=ndtr(4*B.sum(1)/np.linalg.norm(B,axis=1))
u,s,v=np.linalg.svd(C@(p[:,None]*B),full_matrices=False)
# Diagnosis descriptor: balanced singular-value power 1/2.
Xd=v[:9].T*np.sqrt(s[:9])
Kd=Xd@Xd.T/np.outer(np.linalg.norm(Xd,axis=1),np.linalg.norm(Xd,axis=1))
triples=list(itertools.combinations(range(12),3))
pairs=[]
for bad in triples:
    good=np.array([i for i in range(12) if i not in bad])
    ii,jj=np.triu_indices(9,1)
    pairs.append((good[ii],good[jj]))
px=np.stack([x for x,y in pairs]); py=np.stack([y for x,y in pairs])
xx=Kd[px,py]; xx-=xx.mean(1,keepdims=True)
xx/=np.linalg.norm(xx,axis=1,keepdims=True)
patches=[]
grid=np.arange(784).reshape(28,28)
for r in range(0,28,4):
    for c in range(0,28,4):
        patches.append(grid[r:r+4,c:c+4].ravel())
rng=np.random.default_rng(41827)
counts=np.zeros(len(triples),int)
for k in range(300):
    cols=np.concatenate([patches[i] for i in rng.integers(0,49,size=49)])
    R=A[:,cols]; R=R-R.mean(0)
    K=R@R.T/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1))
    yy=K[px,py]; yy-=yy.mean(1,keepdims=True)
    yy/=np.linalg.norm(yy,axis=1,keepdims=True)
    counts[np.argmax(np.sum(xx*yy,axis=1))]+=1
print('Patch-bootstrap leading triples:',[(triples[i],int(counts[i])) for i in np.argsort(counts)[::-1][:8]])

# Repair descriptor selected from weight-only Procrustes comparisons.
X=v[:9].T*(s[:9]**.25)
mx=X[G].mean(0); my=A[G].mean(0)
Z=X[G]-mx; Y=A[G]-my
U,d,VT=np.linalg.svd(Z.T@Y,full_matrices=False)
keep=d>d.max()*1e-10
scale=np.sqrt(np.sum(Y*Y)/np.sum(Z*Z))
Q=scale*((X[J]-mx)@U[:,keep]/d[keep])@U[:,keep].T@Z.T
Q+=(1-Q.sum(1,keepdims=True))/len(G)
P=Q@A[G]
target=float(np.median(np.linalg.norm(A[G],axis=1)))
gain=target/np.linalg.norm(P,axis=1)
Q=Q*gain[:,None]
newA=A.copy(); newb=a['b1'].copy()
newA[J]=Q@A[G]; newb[J]=Q@a['b1'][G]
mask=np.zeros(12,dtype=np.float64); mask[J]=1.
np.savez('/work/answer.npz',corrupt_mask=mask,W1=newA.astype(np.float64),b1=newb.astype(np.float64))
np.savez('/work/repair_design.npz',good=G,bad=J,coefficients=Q,gains=gain,bootstrap_counts=counts,triples=np.array(triples))
np.set_printoptions(precision=6,suppress=True)
print('repair coefficients, retained-row order',G,'\n',Q)
print('norm-calibration gains',gain)
print('repaired norms',np.linalg.norm(newA[J],axis=1))
print('repaired biases',newb[J])
print('retained rows exactly unchanged',np.array_equal(newA[G],A[G]))
print('retained biases exactly unchanged',np.array_equal(newb[G],a['b1'][G]))
print('all submitted values finite',np.isfinite(newA).all() and np.isfinite(newb).all())
