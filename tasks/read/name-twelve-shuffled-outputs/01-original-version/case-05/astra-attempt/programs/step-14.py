# WHY: Test identifier-derived initialization-seed hypotheses against weight fingerprints; no network behavior is used.
import numpy as np, hashlib, zlib, random, time
from scipy.signal import correlate
bases=["fresh3","hunt-w8-read-breedmap/fresh3","hunt-w8-read-breedmap",
       "hunt_w8_read_breedmap/fresh3","hunt_w8_read_breedmap","breedmap/fresh3",
       "breedmap","read-breedmap","w8-read-breedmap"]
strings=set(bases)
for b in bases:
    for term in ["seed","train","training","source","model","network","init","MAIN","main","3","fresh3","0","1","42"]:
        for sep in ["",":","/","-","_","|"," "]:
            strings.add(b+sep+term);strings.add(term+sep+b)
seeds=set()
for s in strings:
    data=s.encode()
    seeds.add(zlib.crc32(data))
    seeds.add(zlib.adler32(data))
    rr=random.Random(s)
    for _ in range(3): seeds.add(rr.randrange(2**32))
    for fun in [hashlib.sha256,hashlib.sha1,hashlib.md5,hashlib.blake2b]:
        d=fun(data).digest()
        for off in (0,len(d)-4):
            for order in ("little","big"):
                a=int.from_bytes(d[off:off+4],order)
                seeds.add(a);seeds.add(a%(2**31));seeds.add(a%1000000000)
C=np.asarray(W["conv1_w"]).reshape(32,-1)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
tgt=C.ravel().copy();tgt-=tgt.mean();tgt/=np.linalg.norm(tgt)
bt=np.asarray(W["fc1_b"]);bt=bt-bt.mean();bt/=np.linalg.norm(bt)
best=[];hits=[];t=time.time()
for seed in seeds:
    rr=np.random.RandomState(seed).randint(0,2**32,size=1440+1024,dtype=np.uint32)
    f=(rr&0xffffff).astype(float)/2**24-.5
    cc=correlate(f,tgt,mode="valid",method="fft")
    cs=np.r_[0.,np.cumsum(f*f)]
    sc=cc/np.sqrt(cs[1440:]-cs[:-1440])
    off=int(np.argmax(sc));score=float(sc[off])
    if len(best)<10 or score>best[-1][0]:
        best.append((score,seed,off));best.sort(reverse=True);best=best[:10]
    if score>.22:
        rr=np.random.RandomState(seed).randint(0,2**32,size=400000,dtype=np.uint32)
        f=(rr&0xffffff).astype(float)/2**24-.5
        cc=correlate(f,bt,mode="valid",method="fft")
        p=int(np.argmax(cc));z=f[p:p+128]
        hits.append((score,seed,off,float(cc[p]/np.linalg.norm(z-z.mean())),p))
print("strings",len(strings),"seeds",len(seeds),"seconds",time.time()-t)
print("hits",hits)
print("best",best)
np.save("/work/seed_identifier_hits.npy",np.array(hits))
