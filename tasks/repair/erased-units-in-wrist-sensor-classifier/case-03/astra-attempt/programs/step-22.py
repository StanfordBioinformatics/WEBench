# WHY: Implement and verify a sparse, exact NumPy RNG-state filter for weight initialization fingerprints.
from pathlib import Path
import numpy as np,time
code=r'''
import numpy as np
def stage(seeds,masks,target,bit_start,bit_stop):
    if len(seeds)==0:return seeds
    m=masks[bit_start:bit_stop]
    k=len(m);n=len(seeds)
    x=seeds.copy();scratch=np.empty_like(x)
    acc=np.zeros((k,n),dtype=np.uint32);temp=np.empty_like(acc)
    nz=np.any(m!=0,axis=0)
    for i in range(624):
        if i:
            np.right_shift(x,np.uint32(30),out=scratch)
            np.bitwise_xor(x,scratch,out=x)
            np.multiply(x,np.uint32(1812433253),out=x)
            np.add(x,np.uint32(i),out=x)
        if nz[i]:
            np.bitwise_and(m[:,i,None],x[None,:],out=temp)
            np.bitwise_xor(acc,temp,out=acc)
    acc^=acc>>np.uint32(16);acc^=acc>>np.uint32(8);acc^=acc>>np.uint32(4)
    par=(np.uint32(0x6996)>>(acc&np.uint32(15)))&np.uint32(1)
    val=np.bitwise_or.reduce(par<<np.arange(k,dtype=np.uint32)[:,None],axis=0)
    key=(int(target)>>bit_start)&((1<<k)-1)
    return seeds[val==key]
def filter_batch(seeds,masks,target,first=6):
    return stage(stage(seeds,masks,target,0,first),masks,target,first,24)
'''
Path("/work/seed_filter_numpy.py").write_text(code)
exec(code)
z=np.load("/work/mt_jump_masks.npz");m=z["masks"];pos=int(z["pos"])
toy=int(np.random.RandomState(42).randint(0,2**32,size=pos+1,dtype=np.uint32)[pos])&0xffffff
for n in [16384,65536,131072]:
    for first in [4,6,8]:
        seeds=np.arange(n,dtype=np.uint32)
        ts=time.time();hits=filter_batch(seeds,m,toy,first)
        dt=time.time()-ts
        print("n",n,"first",first,"seconds",round(dt,4),"rate",round(n/dt),"hits",hits[:20])
        assert 42 in hits
