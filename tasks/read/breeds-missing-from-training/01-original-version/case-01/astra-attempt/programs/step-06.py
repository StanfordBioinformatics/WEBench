# WHY: Implement and validate vectorized MT19937 initialization draws, then
# benchmark comparisons against conv1. No network is evaluated.
import numpy as np, time
code = r'''
import numpy as np
def initial_uniform(seeds, n=135):
    seeds=np.asarray(seeds,dtype=np.uint32)
    lo=np.empty((n+1,len(seeds)),dtype=np.uint32)
    hi=np.empty((n,len(seeds)),dtype=np.uint32)
    s=seeds.copy()
    lo[0]=s
    for i in range(1,397+n):
        s=np.uint32(1812433253)*(s^(s>>np.uint32(30)))+np.uint32(i)
        if i<=n:
            lo[i]=s
        if i>=397:
            hi[i-397]=s
    y=(lo[:n]&np.uint32(0x80000000))|(lo[1:]&np.uint32(0x7fffffff))
    v=hi^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
    v^=v>>np.uint32(11)
    v^=(v<<np.uint32(7))&np.uint32(0x9d2c5680)
    v^=(v<<np.uint32(15))&np.uint32(0xefc60000)
    v^=v>>np.uint32(18)
    return (v&np.uint32(0xffffff)).astype(np.float32)*(1.0/2**24)-0.5
'''
open("/work/init_tools.py","w").write(code)
exec(code)
seeds=np.array([0,1,42,65537,20250317,0xffffffff],dtype=np.uint32)
u=initial_uniform(seeds)
ref=np.stack([(np.random.RandomState(int(s)).randint(0,2**32,size=135,
              dtype=np.uint32)&0xffffff)/2**24-0.5 for s in seeds],axis=1)
print("Maximum generator discrepancy:",np.max(np.abs(u-ref)))
t=W["conv1_w"][:3].reshape(3,45).copy()
t/=np.linalg.norm(t,axis=1,keepdims=True)
t=t.ravel().astype(np.float32)
t/=np.linalg.norm(t)
start=time.time()
best=[]
for startseed in range(0,1000000,10000):
    seeds=np.arange(startseed,startseed+10000,dtype=np.uint32)
    u=initial_uniform(seeds)
    c=(t@u)/np.sqrt(np.sum(u*u,axis=0))
    j=int(np.argmax(c))
    best.append((float(c[j]),int(seeds[j])))
print("Best million-seed short comparisons:",sorted(best,reverse=True)[:12])
print("Seconds:",time.time()-start)
np.savez("/work/init_short.npz",best=np.array(sorted(best,reverse=True)[:100]))
