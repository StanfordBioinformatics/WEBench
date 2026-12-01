# WHY: Check whether the weight-only triple attribution depends on a few conv3 channels.
import numpy as np, itertools
w=np.load('/work/weights.npz')
p=np.load('/work/spatialpaths.npz')
D=p['uniform_0.1_0.5']
common=D.mean(0)
D=D-common
D/=np.linalg.norm(D,axis=1,keepdims=True)
C=w['conv3_w'].sum((2,3))
t=-.4*C.sum(1)-w['conv3_b']
B=np.stack([np.ones(96),common],1)
Q=np.linalg.qr(B)[0]
t=t-Q@(Q.T@t)
X=D.T-Q@(Q.T@D.T)
X/=np.linalg.norm(X,axis=0,keepdims=True)
triples=np.array(list(itertools.combinations(range(16),3)))
A=X[:,triples].transpose(1,0,2)
def rank_for_rows(rows):
    aa=A[:,rows,:]; tt=t[rows]
    gram=np.einsum('tni,tnj->tij',aa,aa)
    rhs=np.einsum('tni,n->ti',aa,tt)
    coef=np.linalg.solve(gram+.1*np.eye(3)[None],rhs[:,:,None])[:,:,0]
    score=np.sum(tt**2)-np.sum(coef*rhs,axis=1)
    score[np.min(coef,axis=1)<0]=np.inf
    return np.argsort(score),coef,score
order,coef,score=rank_for_rows(np.arange(96))
print("Top full-channel triples, coefficients, normalized objective")
for k in order[:10]:
    print(tuple(triples[k]),np.round(coef[k],3),round(score[k]/(t@t),4))
# Equal amplitude comparison gives each selected class the same weight.
eq=A.sum(2)
amps=(eq@t)/(np.sum(eq**2,1)+.1)
escore=(t@t)-(eq@t)*amps
print('Equal-amplitude leaders',[(tuple(triples[k]),round(escore[k]/(t@t),4)) for k in np.argsort(escore)[:5]])
for g in range(4):
    rows=np.setdiff1d(np.arange(96),np.arange(g*24,(g+1)*24))
    order,_,_=rank_for_rows(rows)
    print('omit channel group',g,'top',triples[order[:3]].tolist())
rng=np.random.default_rng(2048)
freq=np.zeros(560,dtype=int)
for _ in range(1000):
    rows=rng.choice(96,96,replace=True)
    order,_,_=rank_for_rows(rows)
    freq[order[0]]+=1
print('Bootstrap class inclusion',np.bincount(triples.ravel(),weights=np.repeat(freq,3),minlength=16)/1000)
print('Bootstrap leading triples',[(tuple(triples[k]),int(freq[k])) for k in np.argsort(freq)[-8:][::-1]])
