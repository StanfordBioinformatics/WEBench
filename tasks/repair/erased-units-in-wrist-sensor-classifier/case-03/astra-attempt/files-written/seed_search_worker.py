
import numpy as np,time,os
from seed_filter_numpy import filter_batch
def search_range(args):
    lo,hi,deadline=args
    mz=np.load("/work/mt_jump_masks.npz");m=mz["masks"];pos=int(mz["pos"])
    z=np.load("/work/weights.npz");row=int(np.load("/work/init_dead_rows.npy")[0])
    key=np.rint((z["W3"][row]+.25)*2**25).astype(np.uint32);target=int(key[0])
    start=time.time();tested=0;collisions=0;found=None
    batch=131072
    for begin in range(lo,hi,batch):
        if time.time()>deadline or os.path.exists("/work/init_seed_match.npz"):break
        n=min(batch,hi-begin)
        seeds=np.arange(n,dtype=np.uint32)+np.uint32(begin)
        candidates=filter_batch(seeds,m,target,first=4)
        tested+=n;collisions+=len(candidates)
        for seed in candidates:
            seed=int(seed)
            raw=np.random.RandomState(seed).randint(0,2**32,size=pos+16,dtype=np.uint32)
            if np.array_equal(raw[pos:pos+16]&np.uint32(0xffffff),key):
                found=seed
                np.savez("/work/init_seed_match.npz",seed=np.array(seed,dtype=np.uint64),offset=np.array(0))
                break
        if found is not None:break
    return {"lo":lo,"hi":hi,"tested":tested,"first_word_matches":collisions,"seed":found,"seconds":time.time()-start}
