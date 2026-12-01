# WHY: Search for exact unchanged-weight fingerprints in initialization RNG streams; no inputs or network behavior are used.
import numpy as np, time
S=np.load('/work/source.npz')
q=np.round((S['W2'][107]*np.sqrt(12)/2+.5)*2**24).astype(np.int64)
q3=np.round((S['W3'][0]+.0625)*2**27).astype(np.int64)
finger=np.array([q3[107],q3[164]])
t=time.time(); matches=[]
# Fixed, broad seed/offset search, with verification against a full 12-weight row.
for seed in range(10000):
    z=np.random.RandomState(seed).randint(0,2**32,size=100000,dtype=np.uint32)&np.uint32(0xffffff)
    hits=np.flatnonzero((z>=q[0]-1)&(z<=q[0]+1))
    for p in hits:
        if p+12<=len(z) and np.max(np.abs(z[p:p+12].astype(np.int64)-q))<=1:
            matches.append((seed,int(p),'W2'))
    hits=np.flatnonzero(z[:-57]==finger[0])
    for p in hits:
        if z[p+57]==finger[1]:
            matches.append((seed,int(p),'W3'))
    if matches:
        break
print('elapsed',time.time()-t,'last seed',seed,'matches',matches)
if matches:
    np.save('/work/init_matches.npy', np.array([[x[0],x[1],2 if x[2]=='W2' else 3] for x in matches]))
