# WHY: Detect unmodified uniform-initialization values and search PRNG seeds using weights alone.
import numpy as np, time
z=np.load('/work/source.npz'); C=z['W3']; D=z['W4']
grid=np.abs(C*2**27-np.rint(C*2**27))<1e-8
print('W3 rows with most exact initial-grid values:')
ix=np.argsort(-grid.sum(axis=1))[:20]
for i in ix: print(i,grid[i].sum(),np.linalg.norm(C[i]),np.max(np.abs(C[i])))
cand=np.flatnonzero((grid.sum(axis=1)>240)&(np.max(np.abs(C),axis=1)<=.0625))
if len(cand)==0:
    cand=np.array([ix[0]])
i=int(cand.min()); js=np.flatnonzero(grid[i])[:8]
offset=12*96+12+256*12+256+256*i
target=np.rint((C[i,js]+.0625)*2**27).astype(np.uint32)
print('fingerprint row',i,'offset',offset,'js',js,'targets',target)
t=time.time(); matches=[]; best=[]
for seed in range(20000):
    r=np.random.RandomState(seed).randint(0,2**32,size=offset+int(js.max())+1,dtype=np.uint32)
    vals=r[offset+js]&0xffffff
    n=int((vals==target).sum())
    if n: matches.append((seed,n))
    if n>=6:
        print('SEED FOUND',seed,n); break
print('matches',matches[:30],'seconds',time.time()-t)
np.savez('/work/fingerprint.npz',row=i,js=js,offset=offset,target=target,matches=np.array(matches))
