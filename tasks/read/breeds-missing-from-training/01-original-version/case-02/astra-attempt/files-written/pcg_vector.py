
import numpy as np
MASK32=np.uint64(0xffffffff)
MLO=np.uint64(0x4385df649fccf645)
MHI=np.uint64(0x2360ed051fc65da4)
def seed_words(roots):
    roots=np.asarray(roots,dtype=np.uint32)
    pool=np.empty((4,len(roots)),dtype=np.uint32)
    hc=0x43b0d7e5
    def hm(v):
        nonlocal hc
        x=np.asarray(v,dtype=np.uint32)^np.uint32(hc)
        hc=(hc*0x931e8875)&0xffffffff
        x=x*np.uint32(hc)
        return x^(x>>16)
    for i in range(4):
        pool[i]=hm(roots if i==0 else np.zeros(len(roots),np.uint32))
    for i in range(4):
        for j in range(4):
            if i!=j:
                y=hm(pool[i])
                v=np.uint32(0xca01f9dd)*pool[j]-np.uint32(0x4973f715)*y
                pool[j]=v^(v>>16)
    hc=0x8b51f9dd
    words=np.empty((8,len(roots)),dtype=np.uint32)
    for i in range(8):
        v=pool[i%4]^np.uint32(hc)
        hc=(hc*0x58f38ded)&0xffffffff
        v=v*np.uint32(hc)
        words[i]=v^(v>>16)
    return words
def step(lo,hi,il,ih):
    a=lo&MASK32;b=lo>>np.uint64(32)
    p=a*np.uint64(0x9fccf645)
    t=b*np.uint64(0x9fccf645)+(p>>np.uint64(32))
    w=(t&MASK32)+a*np.uint64(0x4385df64)
    upper=b*np.uint64(0x4385df64)+(t>>np.uint64(32))+(w>>np.uint64(32))
    product=lo*MLO
    nl=product+il
    nh=hi*MLO+lo*MHI+upper+ih+(nl<product).astype(np.uint64)
    return nl,nh
def init(roots):
    w=seed_words(roots).astype(np.uint64)
    v=w[0::2]|(w[1::2]<<np.uint64(32))
    il=(v[3]<<np.uint64(1))|np.uint64(1)
    ih=(v[2]<<np.uint64(1))|(v[3]>>np.uint64(63))
    lo=il+v[1]
    hi=ih+v[0]+(lo<il).astype(np.uint64)
    lo,hi=step(lo,hi,il,ih)
    return lo,hi,il,ih
def output(lo,hi):
    r=hi>>np.uint64(58)
    v=hi^lo
    return (v>>r)|(v<<((np.uint64(64)-r)&np.uint64(63)))
def raw_words(roots,n64):
    lo,hi,il,ih=init(roots)
    out=[]
    for _ in range(n64):
        lo,hi=step(lo,hi,il,ih)
        v=output(lo,hi)
        out.extend([(v&MASK32).astype(np.uint32),(v>>np.uint64(32)).astype(np.uint32)])
    return np.asarray(out)
