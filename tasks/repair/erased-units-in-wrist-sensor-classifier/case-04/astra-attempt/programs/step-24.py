# WHY: Benchmark exact seed recovery using sparse linear PRNG masks and vectorized seed initialization.
import numpy as np,time
d=np.load("/work/mt_linear_signature.npz")
masks=d["masks"];sig=d["signature"];index=int(d["index"])
positions=np.flatnonzero(np.any(masks!=0,axis=0))
print("union support",len(positions),"max index",positions[-1])
compact=masks[:,positions]
target=int(sig[0])
start=time.time();found=[];short=[]
lo=1_200_000;hi=2_200_000;batch=16384
for begin in range(lo,hi,batch):
    stop=min(begin+batch,hi)
    x=np.arange(begin,stop,dtype=np.uint32)
    temp=np.empty_like(x)
    states=np.empty((len(positions),len(x)),dtype=np.uint32)
    posmap={int(p):i for i,p in enumerate(positions)}
    if 0 in posmap:states[posmap[0]]=x
    for i in range(1,int(positions[-1])+1):
        np.right_shift(x,30,out=temp)
        np.bitwise_xor(x,temp,out=x)
        np.multiply(x,np.uint32(1812433253),out=x)
        np.add(x,np.uint32(i),out=x)
        if i in posmap:states[posmap[i]]=x
    survivors=np.arange(stop-begin)
    for bit in range(24):
        nz=np.flatnonzero(compact[bit])
        v=np.bitwise_xor.reduce(states[nz[:,None],survivors[None,:]]&compact[bit,nz,None],axis=0)
        # Vectorized parity reduction.
        v^=v>>16;v^=v>>8;v^=v>>4;v^=v>>2;v^=v>>1
        survivors=survivors[(v&1)==((target>>bit)&1)]
        if not len(survivors):break
    for i in survivors:
        seed=begin+int(i);short.append(seed)
        raw=np.random.RandomState(seed).randint(0,2**32,size=index+16,dtype=np.uint32)
        if np.array_equal(raw[index:index+16]&0xffffff,sig):
            found.append(seed);print("EXACT MATCH",seed)
    if found:break
print("seconds",time.time()-start,"24-bit candidates",short,"matches",found)
np.savez("/work/vector_seed_search.npz",matches=np.array(found,dtype=np.uint64))
