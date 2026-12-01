# WHY: Seek a multi-coordinate initialization fingerprint in weight differences, solely to diagnose row provenance.
import numpy as np,time
A=np.load("/work/source.npz")["W1"]
sel=[0,1,26,27]; target=A[0,sel]-A[0,0]
def init_corners(seeds):
    s=np.empty((624,len(seeds)),dtype=np.uint32); s[0]=seeds
    for i in range(1,624):
        p=s[i-1]
        s[i]=np.uint32(1812433253)*(p^(p>>np.uint32(30)))+np.uint32(i)
    out=[]
    for i in sel:
        y=(s[i]&np.uint32(0x80000000))|(s[i+1]&np.uint32(0x7fffffff))
        z=s[i+397]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        z^=z>>np.uint32(11); z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000); z^=z>>np.uint32(18)
        out.append((z&np.uint32(0xffffff)).astype(np.float64)/(2**24*14)-1/28)
    return np.stack(out,axis=1)
t=time.time(); best=[]
for start in range(0,5000000,20000):
    seeds=np.arange(start,start+20000,dtype=np.uint32); ini=init_corners(seeds)
    err=np.max(abs(ini-ini[:,0,None]-target),axis=1)
    q=np.argmin(err)
    if len(best)<10 or err[q]<best[-1][0]:
        best.append((float(err[q]),int(seeds[q]),ini[q]-ini[q,0]-target))
        best=sorted(best,key=lambda x:x[0])[:10]
print("elapsed",time.time()-t,"best fingerprints")
for r in best: print(r)
np.savez("/work/broad_seed_scan.npz",seeds=np.array([r[1] for r in best]),errors=np.array([r[0] for r in best]))
