# WHY: Check alternative RNG encodings and plausible larger seed ranges against exact weight fingerprints.
import numpy as np, time, importlib.util
S=np.load('/work/source.npz')
for name in ['z3','pyscipopt','numba']:
    try:
        print(name,importlib.util.find_spec(name) is not None)
    except ImportError:
        print(name,'unavailable')
f=np.round((S['W3'][0,[107,164]]+.0625)*2**27).astype(np.int64)
q=np.round((S['W2'][107]*np.sqrt(12)/2+.5)*2**24).astype(np.int64)
t=time.time(); matches=[]
for seed in range(10000):
    z=np.random.RandomState(seed).randint(0,2**32,size=100000,dtype=np.uint32)
    hi=z>>8
    for p in np.flatnonzero(hi[:-57]==f[0]):
        if hi[p+57]==f[1]:
            matches.append((seed,int(p),3,1))
    if matches: break
print('high-bit offset search',matches,'seconds',time.time()-t)
if not matches:
    # Calendar-like training seeds are a separately specified fixed search range.
    for seed in range(20200000,20270000):
        z=np.random.RandomState(seed).randint(0,2**32,size=4657,dtype=np.uint32)
        for mode in [0,1]:
            a=(z[4599]&0xffffff) if mode==0 else (z[4599]>>8)
            bb=(z[4656]&0xffffff) if mode==0 else (z[4656]>>8)
            if a==f[0] and bb==f[1]:
                matches.append((seed,4599,3,mode))
        if matches: break
print('all matches',matches,'elapsed',time.time()-t)
if matches:
    np.save('/work/init_matches.npy',np.array(matches))
