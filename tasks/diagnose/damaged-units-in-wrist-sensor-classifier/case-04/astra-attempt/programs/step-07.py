# WHY: Extend the exact parameter-fingerprint search to larger initialization seeds, using unchanged weights only.
import numpy as np, time
S=np.load('/work/source.npz')
q=np.round((S['W2'][107]*np.sqrt(12)/2+.5)*2**24).astype(np.int64)
f=np.round((S['W3'][0,[107,164]]+.0625)*2**27).astype(np.int64)
t=time.time(); matches=[]
special=[20240101,20250101,20260101,20240229,20250301,1234567,12345678,123456789,987654321,314159,271828,8675309,2147483647,4294967295,202400,202500,202600]
for seed in special:
    z=np.random.RandomState(seed).randint(0,2**32,size=100000,dtype=np.uint32)&np.uint32(0xffffff)
    for p in np.flatnonzero((z[:-11]>=q[0]-1)&(z[:-11]<=q[0]+1)):
        if np.max(np.abs(z[p:p+12].astype(np.int64)-q))<=1:
            matches.append((seed,int(p),2))
    for p in np.flatnonzero(z[:-57]==f[0]):
        if z[p+57]==f[1]:
            matches.append((seed,int(p),3))
    if matches: break
if not matches:
    for seed in range(10000,1000000):
        z=np.random.RandomState(seed).randint(0,2**32,size=4657,dtype=np.uint32)
        if abs(int(z[2448]&np.uint32(0xffffff))-q[0])<=1:
            zz=(z[2448:2460]&np.uint32(0xffffff)).astype(np.int64)
            if np.max(np.abs(zz-q))<=1:
                matches.append((seed,2448,2))
        if int(z[4599]&np.uint32(0xffffff))==f[0] and int(z[4656]&np.uint32(0xffffff))==f[1]:
            matches.append((seed,4599,3))
        if matches: break
print('elapsed',time.time()-t,'last seed',seed,'matches',matches)
if matches:
    np.save('/work/init_matches.npy', np.array(matches))
