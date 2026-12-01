import numpy as np
import seed_vector as sv
def draw_fast(seeds):
    saved={}; s=seeds.copy(); tmp=np.empty_like(s)
    bs=set(sv.base)
    if 0 in bs:saved[0]=s.copy()
    mult=np.uint32(1812433253)
    for k in range(1,max(sv.base)+1):
        np.right_shift(s,30,out=tmp)
        np.bitwise_xor(s,tmp,out=s)
        np.multiply(s,mult,out=s)
        np.add(s,np.uint32(k),out=s)
        if k in bs:saved[k]=s.copy()
    for k in sv.ops:
        y=(saved[k-624]&np.uint32(0x80000000))|(saved[k-623]&np.uint32(0x7fffffff))
        saved[k]=saved[k-227]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
    y=saved[sv.n]
    y=y^(y>>np.uint32(11))
    y=y^((y<<np.uint32(7))&np.uint32(0x9d2c5680))
    y=y^((y<<np.uint32(15))&np.uint32(0xefc60000))
    return y^(y>>np.uint32(18))
