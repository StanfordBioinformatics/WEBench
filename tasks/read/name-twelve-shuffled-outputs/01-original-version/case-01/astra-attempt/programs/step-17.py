# WHY: Search seeds 200000–999999 using short weight fingerprints, confirming any candidate on a larger disjoint portion of conv2 weights.
import numpy as np, time
offsets=np.array([1440,1472,1568,1600,1696,1728,2880,2912,2944,3008,3040,3072])
n=256
v=W["conv2_w"].ravel()[:n].copy()
v-=v.mean();v/=np.linalg.norm(v)*np.sqrt(n)
ix=offsets[:,None]+np.arange(n)[None,:]
tail=W["conv2_w"].ravel()[1024:8192].copy()
tail-=tail.mean();tail/=np.linalg.norm(tail)*np.sqrt(len(tail))
hits=[];screen=0;t=time.time()
for seed in range(200000,1000000):
    r=np.random.RandomState(seed).randint(0,2**32,size=3328,dtype=np.uint32)
    z=((r & np.uint32(0xffffff)).astype(float)/2**24-.5)*np.sqrt(12)
    c=np.einsum("ij,j->i",z[ix],v)
    js=np.flatnonzero(abs(c)>.27)
    if len(js):
        screen+=1
        rr=np.random.RandomState(seed).randint(0,2**32,size=12000,dtype=np.uint32)
        zz=((rr & np.uint32(0xffffff)).astype(float)/2**24-.5)*np.sqrt(12)
        for j in js:
            off=int(offsets[j])
            score=float(zz[off+1024:off+8192]@tail)
            if abs(score)>.08:
                hits.append((seed,off,float(c[j]),score))
print("elapsed",time.time()-t,"screened",screen,"confirmed",hits)
np.save("/work/seed_scan_1m.npy",np.asarray(hits))
