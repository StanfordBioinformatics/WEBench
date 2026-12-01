# WHY: Perform an accelerated exact PRNG-seed search against stored weights, with two CPU workers.
from pathlib import Path
import numpy as np,time,sys,multiprocessing as mp
code = r'''
import numpy as np
def search_range(args):
    lo,hi=args
    d=np.load("/work/mt_linear_signature.npz")
    masks=d["masks"];sig=d["signature"];index=int(d["index"])
    positions=np.flatnonzero(np.any(masks!=0,axis=0))
    compact=masks[:,positions];target=int(sig[0])
    posmap={int(p):i for i,p in enumerate(positions)}
    nonzero=[np.flatnonzero(compact[b]) for b in range(24)]
    batch=16384;matches=[];short=0
    for begin in range(lo,hi,batch):
        stop=min(begin+batch,hi)
        x=np.arange(begin,stop,dtype=np.uint32);temp=np.empty_like(x)
        states=np.empty((len(positions),len(x)),dtype=np.uint32)
        if 0 in posmap:states[posmap[0]]=x
        for i in range(1,int(positions[-1])+1):
            np.right_shift(x,30,out=temp)
            np.bitwise_xor(x,temp,out=x)
            np.multiply(x,np.uint32(1812433253),out=x)
            np.add(x,np.uint32(i),out=x)
            if i in posmap:states[posmap[i]]=x
        survivors=np.arange(stop-begin)
        for bit in range(24):
            nz=nonzero[bit]
            v=np.bitwise_xor.reduce(states[nz[:,None],survivors[None,:]]&compact[bit,nz,None],axis=0)
            v^=v>>16;v^=v>>8;v^=v>>4;v^=v>>2;v^=v>>1
            survivors=survivors[(v&1)==((target>>bit)&1)]
            if not len(survivors):break
        for i in survivors:
            seed=begin+int(i);short+=1
            raw=np.random.RandomState(seed).randint(0,2**32,size=index+16,dtype=np.uint32)
            if np.array_equal(raw[index:index+16]&0xffffff,sig):
                matches.append(seed)
                np.savez("/work/exact_seed_found.npz",seed=np.array(seed,dtype=np.uint64))
                return lo,begin+batch,short,matches
    return lo,hi,short,matches
'''
Path("/work/seed_worker.py").write_text(code)
sys.path.insert(0,"/work")
from seed_worker import search_range
start=time.time()
ranges=[(2_200_000,102_200_000),(102_200_000,202_200_000)]
with mp.get_context("fork").Pool(2) as pool:
    result=pool.map(search_range,ranges)
print("seconds",time.time()-start,"results",result)
np.savez("/work/seed_progress.npz",end=np.array(202_200_000,dtype=np.uint64))
