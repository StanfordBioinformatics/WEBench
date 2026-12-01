
import numpy as np
def partial_scores(seeds, target, K=64):
    seeds=np.asarray(seeds,dtype=np.uint32)
    n=len(seeds)
    early=np.empty((K+1,n),dtype=np.uint32)
    early[0]=seeds
    cur=seeds.copy()
    tmp=np.empty(n,dtype=np.uint32)
    v=np.empty(n,dtype=np.uint32)
    r=np.empty(n,dtype=np.uint32)
    scores=np.zeros(n,dtype=np.float64)
    for k in range(1,397+K):
        np.right_shift(cur,30,out=tmp)
        np.bitwise_xor(cur,tmp,out=cur)
        np.multiply(cur,np.uint32(1812433253),out=cur)
        np.add(cur,np.uint32(k),out=cur)
        if k<=K: early[k]=cur
        if k>=397:
            i=k-397
            np.bitwise_and(early[i],np.uint32(0x80000000),out=v)
            np.bitwise_and(early[i+1],np.uint32(0x7fffffff),out=tmp)
            np.bitwise_or(v,tmp,out=v)
            np.right_shift(v,1,out=r)
            np.bitwise_xor(r,cur,out=r)
            np.bitwise_and(v,np.uint32(1),out=tmp)
            np.multiply(tmp,np.uint32(0x9908b0df),out=tmp)
            np.bitwise_xor(r,tmp,out=r)
            np.right_shift(r,11,out=tmp); np.bitwise_xor(r,tmp,out=r)
            np.left_shift(r,7,out=tmp); np.bitwise_and(tmp,np.uint32(0x9d2c5680),out=tmp); np.bitwise_xor(r,tmp,out=r)
            np.left_shift(r,15,out=tmp); np.bitwise_and(tmp,np.uint32(0xefc60000),out=tmp); np.bitwise_xor(r,tmp,out=r)
            np.right_shift(r,18,out=tmp); np.bitwise_xor(r,tmp,out=r)
            np.bitwise_and(r,np.uint32(0xffffff),out=r)
            scores+=(r.astype(np.float64)/16777216.0-0.5)*target[i]
    return scores
