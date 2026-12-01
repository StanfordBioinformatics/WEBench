# WHY: Measure stability of the weight-only triple comparison, without using EXECUTE behavior as an objective.
import numpy as np,itertools
z=np.load('/work/weights.npz');st=np.load('/work/static.npz')
rng=np.random.default_rng(91733)
a=z['conv3_w'].reshape(96,-1);b=z['conv3_b'];rn=np.linalg.norm(a,axis=1)
D=(z['fc2_w']-z['fc2_w'].mean(0))@z['fc1_w']@st['C6']@st['C5']@(np.eye(96)+.5*st['C4'])
D/=np.linalg.norm(D,axis=1,keepdims=True)
comb=np.array(list(itertools.combinations(range(16),3)))
X=np.stack([np.ones(96),b,rn],1)
P=np.eye(96)-X@np.linalg.pinv(X)
d=D@P;dn=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
sums=dn[comb].sum(1);sums/=np.linalg.norm(sums,axis=1,keepdims=True)
A2=z['conv2_w'].reshape(64,-1)
n2=np.linalg.norm(A2,axis=1)
csd=a.reshape(96,64,9).std((0,2))
for name,weights in [
    ('uniform',np.ones(64)),('conv2norm',n2),('sqrt_conv2norm',np.sqrt(n2)),
    ('inv_conv2norm',1/n2),('inv_noise',1/csd),('inv_noise_variance',1/csd**2)]:
    weights/=weights.mean()
    r=P@(a.reshape(96,64,9)*weights[None,:,None]).mean((1,2))
    score=-sums@r/np.linalg.norm(r)
    ix=np.argsort(-score)[:4]
    print(name,[(comb[i].tolist(),round(score[i],4)) for i in ix])
# Resample conv3 output-channel coordinates. This is uncertainty in a weight summary,
# not training or fitting against network examples.
r0=a.mean(1)
votes=np.zeros(len(comb),int)
single=np.zeros(16,int)
for k in range(2000):
    ix=rng.integers(0,96,96)
    xb=X[ix]; rb=r0[ix];db=D[:,ix]
    proj=np.eye(96)-xb@np.linalg.pinv(xb)
    rb=proj@rb
    db=db@proj
    db/=np.linalg.norm(db,axis=1,keepdims=True)+1e-12
    ss=db[comb].sum(1)
    score=-(ss@rb)/(np.linalg.norm(ss,axis=1)+1e-12)
    best=np.argmax(score)
    votes[best]+=1;single[comb[best]]+=1
print('Output-channel bootstrap leading triples:')
for i in np.argsort(-votes)[:12]:print(comb[i],votes[i])
print('Inclusion frequencies:',np.round(single/2000,3))
np.savez('/work/bootstrap.npz',comb=comb,votes=votes,inclusion=single/2000)
