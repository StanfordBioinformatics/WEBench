# WHY: Use a covariance derived from conv4 weights to account for unknown folded input-channel means, then re-rank weight-only class-sum alignments.
import numpy as np, itertools
z=np.load('/work/weights.npz'); dd=np.load('/work/directions.npz')
K=dd['K']; b=z['conv4_b']; U=z['conv3_w'].reshape(96,-1)
X=np.column_stack([np.ones(96),K.sum(1),K@z['conv3_b'],K@U.sum(1),K@np.linalg.norm(U,axis=1)])
D=dd['signed'].copy(); D/=np.maximum(np.sqrt(np.mean(D*D,axis=0)),1e-9)
D/=np.linalg.norm(D,axis=1,keepdims=True)
triples=np.array(list(itertools.combinations(range(16),3)))
target=np.where(np.all(triples==[5,6,15],1))[0][0]
e,Q=np.linalg.eigh(K@K.T)
for lam in [0,.01,.03,.1,.3,1,3,10]:
    whit=(Q/(np.sqrt(1+lam*e))[None,:])@Q.T
    xx=whit@X
    P=np.eye(96)-xx@np.linalg.pinv(xx)
    r=P@whit@b
    E=D@whit@P
    v=-E[triples].sum(1)
    scores=v@r/np.maximum(np.linalg.norm(v,axis=1),1e-12)
    order=np.argsort(scores)[::-1]
    print('covariance multiplier',lam,'top',[(triples[i].tolist(),round(float(scores[i]),3)) for i in order[:5]],
          'rank 5,6,15',int(np.where(order==target)[0][0])+1)
# Summarize measured portrait responses only (no model fitting).
arrays=[]
for p in range(1,9):
    q=np.load(f'/work/pass_{p}.npz')
    if p==1: print('execute file keys',q.files)
    a=q['source__outputs']
    arrays.append(a)
a=np.stack(arrays)
print('portrait self-label wins, out of 8 per intended appearance:',(a.argmax(2)==np.arange(16)).sum(0))
print('overall winning-unit counts:',np.bincount(a.argmax(2).ravel(),minlength=16))
print('mean diagonal logits:',np.diagonal(a,axis1=1,axis2=2).mean(0).round(3))
