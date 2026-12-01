# WHY: Continue the weight-only initialization fingerprint search; any match
# must agree across all first-layer filters, not just the screening coefficients.
import numpy as np, time
code=r'''
import numpy as np, time
exec(open("/work/init_tools.py").read())
def search_range(W,begin,end):
    t=W["conv1_w"].ravel()[:32].astype(np.float32).copy()
    t/=np.linalg.norm(t)
    f=W["conv1_w"].reshape(32,45).copy()
    f/=np.linalg.norm(f,axis=1,keepdims=True)
    f=f.ravel();f/=np.linalg.norm(f)
    best=[];matches=[];screened=0;st=time.time()
    for lo in range(begin,end,20000):
        seeds=np.arange(lo,min(lo+20000,end),dtype=np.uint32)
        u=initial_uniform(seeds,n=32)
        c=(t@u)/np.sqrt(np.sum(u*u,axis=0))
        for j in np.flatnonzero(c>0.72):
            seed=int(seeds[j])
            r=np.random.RandomState(seed).randint(0,2**32,size=1440,dtype=np.uint32)
            v=(r&0xffffff).astype(np.float64)/2**24-0.5
            score=float(v@f/np.linalg.norm(v));screened+=1
            if len(best)<10 or score>best[-1][0]:
                best.append((score,seed,float(c[j])))
                best.sort(reverse=True);best=best[:10]
            if score>0.5:
                matches.append((score,seed,float(c[j])))
        last=lo+len(seeds)
        if matches:break
    print("Range:",begin,last,"seconds:",time.time()-st,"verified:",screened)
    print("Best:",best)
    print("Strong matches:",matches)
    np.savez(f"/work/init_range_{begin}.npz",best=np.array(best),
             matches=np.array(matches),scanned_to=np.array(last))
    return matches,last
'''
open("/work/init_search.py","w").write(code)
exec(code)
search_range(W,100000000,600000000)
