# WHY: Assess the stability of the weight-only diagnosis by resampling hidden units and comparing the closest alternatives.
import numpy as np
from itertools import product
W=np.load("/work/weights.npz")
A,V,b=W["fc1_w"],W["fc2_w"],W["fc1_b"]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
tslist=[]
U=[]
for ts in product(*[[-1]+g for g in groups]):
    if ts==(-1,-1,-1):continue
    d=sum((4*V[t]-V[g].sum(0) for g,t in zip(groups,ts) if t>=0),start=np.zeros(128))
    tslist.append(ts)
    U.append(np.sign(d))
U=np.array(U).T
y=A.mean(1)
Z=np.c_[np.ones(128),A.std(1),V.std(0),V.max(0),V.mean(0),b]
def scores(ix):
    z=Z[ix]; yy=y[ix]; uu=U[ix]
    yy=yy-z@np.linalg.lstsq(z,yy,rcond=None)[0]
    uu=uu-z@np.linalg.lstsq(z,uu,rcond=None)[0]
    return yy@uu/(np.linalg.norm(yy)*np.linalg.norm(uu,axis=0))
s=scores(np.arange(128))
order=np.argsort(s)[::-1]
print("full-data top six",[(tslist[k],float(s[k])) for k in order[:6]])
rng=np.random.default_rng(2026)
wins=np.zeros(len(tslist),int)
pairwins=np.zeros(len(tslist),int)
best=tslist.index((0,1,9))
for r in range(3000):
    ix=rng.integers(0,128,128)
    sc=scores(ix)
    wins[np.nanargmax(sc)]+=1
    pairwins+=(sc[best]>sc)
print("bootstrap winner counts, out of 3000:")
for k in np.argsort(wins)[::-1][:10]:
    print(tslist[k],int(wins[k]))
print("bootstrap pairwise support for (0,1,9):")
for t in [(0,-1,9),(-1,1,9),(0,1,-1),(5,1,9),(0,7,9)]:
    k=tslist.index(t)
    print("against",t,float(pairwins[k]/3000))
print("leave-one-unit-out winner counts:")
wc=np.zeros(len(tslist),int)
for i in range(128):
    sc=scores(np.delete(np.arange(128),i))
    wc[np.argmax(sc)]+=1
for k in np.argsort(wc)[::-1][:5]:
    print(tslist[k],int(wc[k]))
