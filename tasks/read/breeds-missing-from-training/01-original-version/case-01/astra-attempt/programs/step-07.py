# WHY: Expand the initialization search efficiently, with full-filter
# verification to distinguish genuine fingerprints from chance short matches.
import numpy as np, time
exec(open("/work/init_tools.py").read())
t=W["conv1_w"].ravel()[:32].astype(np.float32).copy()
t/=np.linalg.norm(t)
full=W["conv1_w"].reshape(32,45).copy()
full/=np.linalg.norm(full,axis=1,keepdims=True)
full=full.ravel(); full/=np.linalg.norm(full)
for batch in (5000,20000,50000):
    st=time.time()
    for lo in range(0,1000000,batch):
        u=initial_uniform(np.arange(lo,lo+batch,dtype=np.uint32),n=32)
        c=(t@u)/np.sqrt(np.sum(u*u,axis=0))
    print("batch",batch,"seconds per million",time.time()-st)
start=time.time()
best=[]; matches=[]; screened=0; last=0
for lo in range(1000000,100000000,20000):
    seeds=np.arange(lo,min(lo+20000,100000000),dtype=np.uint32)
    u=initial_uniform(seeds,n=32)
    c=(t@u)/np.sqrt(np.sum(u*u,axis=0))
    for j in np.flatnonzero(c>0.72):
        seed=int(seeds[j])
        r=np.random.RandomState(seed).randint(0,2**32,size=1440,dtype=np.uint32)
        v=(r&0xffffff).astype(np.float64)/2**24-0.5
        score=float(v@full/np.linalg.norm(v))
        screened+=1
        if len(best)<10 or score>best[-1][0]:
            best.append((score,seed,float(c[j])))
            best.sort(reverse=True);best=best[:10]
        if score>0.5:
            matches.append((score,seed,float(c[j])))
    last=lo+len(seeds)
    if matches:
        break
print("Scanned through:",last,"verified candidates:",screened)
print("Best full comparisons:",best)
print("Strong matches:",matches)
print("Seconds:",time.time()-start)
np.savez("/work/init_wide.npz",best=np.array(best),matches=np.array(matches),
         scanned_to=np.array(last))
